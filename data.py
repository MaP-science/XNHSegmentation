"""Loading, normalizing, splitting and chopping the volumes, plus the patch loaders."""

import nibabel as nib
import numpy as np
import torch
import torchio as tio
from torch.utils.data import DataLoader

import config


def make_foreground_mask(shape):
    """Binary mask of the cylindrical field of view: the largest circle that fits inside
    each slice (first two axes), the same for every slice along the last axis."""
    nx, ny, nz = shape
    x, y = np.ogrid[:nx, :ny]
    radius = min(nx, ny) / 2
    circle = (x - (nx - 1) / 2) ** 2 + (y - (ny - 1) / 2) ** 2 <= radius ** 2
    return np.repeat(circle[:, :, None], nz, axis=2).astype(np.uint8)


def read_nifti(path, dtype):
    """Read a NIfTI file as a 3D array. Extra size-1 dimensions, e.g. (X, Y, Z, 1), are removed."""
    volume = np.squeeze(nib.load(path).get_fdata()).astype(dtype)
    if volume.ndim != 3:
        raise ValueError(f"{path} should be 3D after squeezing, but has shape {volume.shape}.")
    return volume


def load_volume(info):
    """Read the image and labels of one volume, and make its foreground mask."""
    image = read_nifti(config.DATA_DIR + info["image"], np.float32)
    label = read_nifti(config.DATA_DIR + info["label"], np.uint8)
    if image.shape != label.shape:
        raise ValueError(f"Image {image.shape} and labels {label.shape} have different shapes.")
    mask = make_foreground_mask(image.shape)
    return image, label, mask


def normalize(image, mask):
    """Z-score normalization using only the voxels inside the foreground mask."""
    foreground = image[mask > 0]
    return (image - foreground.mean()) / foreground.std()


def split_quarters(volume):
    """Split along the last axis: quarters 1+2 = train, 3 = validation, 4 = unused."""
    q = volume.shape[-1] // 4
    return volume[..., :2 * q], volume[..., 2 * q:3 * q]


def chop(volume):
    """Cut a volume into overlapping chunks along the last axis."""
    n = volume.shape[-1]
    if n <= config.CHUNK_SIZE:
        return [volume]
    starts = list(range(0, n - config.CHUNK_SIZE + 1, config.CHUNK_STEP))
    if starts[-1] != n - config.CHUNK_SIZE:   # make sure the end is covered
        starts.append(n - config.CHUNK_SIZE)
    return [volume[..., s:s + config.CHUNK_SIZE] for s in starts]


def make_subject(image, label, mask):
    """Wrap one chunk as a TorchIO subject (background voxels set to 0)."""
    image = np.where(mask == 0, 0, image).astype(np.float32)
    return tio.Subject(
        image=tio.ScalarImage(tensor=torch.from_numpy(image[None])),
        label=tio.LabelMap(tensor=torch.from_numpy(label[None])),
        Fg_mask=tio.LabelMap(tensor=torch.from_numpy(mask[None])),
    )


def build_subjects():
    """Return the lists of training and validation subjects from all volumes."""
    train, val = [], []
    for name, info in config.VOLUMES.items():
        image, label, mask = load_volume(info)
        image = normalize(image, mask)

        (img_tr, img_va), (lab_tr, lab_va), (msk_tr, msk_va) = (
            split_quarters(image), split_quarters(label), split_quarters(mask))

        train += [make_subject(i, l, m) for i, l, m in zip(chop(img_tr), chop(lab_tr), chop(msk_tr))]
        val += [make_subject(i, l, m) for i, l, m in zip(chop(img_va), chop(lab_va), chop(msk_va))]
        print(f"{name}: {len(chop(img_tr))} training chunks, {len(chop(img_va))} validation chunks")
    return train, val


def augmentation():
    """Random flip + random rotation/scaling, applied to half of the training subjects."""
    spatial = tio.OneOf({
        tio.RandomAffine(scales=(0.3, 1), isotropic=True, degrees=180, default_pad_value=0): 0.8,
        tio.RandomAffine(scales=(1, 3), isotropic=True, degrees=180, default_pad_value=0): 0.2,
    })
    augment = tio.Compose([tio.RandomFlip(flip_probability=0.5), spatial])
    return tio.OneOf({augment: 0.5, tio.Compose([]): 0.5})


def make_loader(subjects, transform, shuffle):
    """Sample patches (mostly from the foreground) and batch them."""
    queue = tio.Queue(
        tio.SubjectsDataset(subjects, transform=transform),
        max_length=config.QUEUE_LENGTH,
        samples_per_volume=config.SAMPLES_PER_VOLUME,
        sampler=tio.data.WeightedSampler(config.PATCH_SIZE, "Fg_mask"),
        shuffle_subjects=shuffle,
        shuffle_patches=shuffle,
        num_workers=0,
    )
    return DataLoader(queue, batch_size=config.BATCH_SIZE, num_workers=0)


def get_loaders():
    train, val = build_subjects()
    return make_loader(train, augmentation(), shuffle=True), make_loader(val, None, shuffle=False)