"""Segment every volume in a folder with the trained model.

Set PREDICT_INPUT_DIR and PREDICT_OUTPUT_DIR in config.py, then run:
    python predict.py
Each volume is saved as <volume>_pred.nii.gz, e.g. vol1.nii -> predictions/vol1_pred.nii.gz.
The model used is OUTPUT_DIR/<MODEL>_<LOSS>_best.pt (the best model from train.py).

The model settings in config.py (MODEL, NUM_CLASSES, N_DIM, PATCH_SIZE) must be the same as in training.
The volume is cut into overlapping patches (TorchIO grid sampler), each patch is predicted, and the
patches are put back together (TorchIO grid aggregator, Note that overlapping parts are not averaged).
To save memory, this is done in chunks of slices along the last axis.
"""

import os

import nibabel as nib
import numpy as np
import torch
import torchio as tio
from torch.utils.data import DataLoader

import config
from data import make_foreground_mask, normalize, read_nifti
from models import get_model, pick_output


def load_model(weights_path, device):
    model = get_model()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_chunk(model, image, device):
    """Class probabilities (classes, X, Y, Z) for one chunk, from overlapping patches."""
    subject = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(image[None])))
    sampler = tio.GridSampler(subject, config.PATCH_SIZE, config.PATCH_OVERLAP)
    aggregator = tio.GridAggregator(sampler, overlap_mode="crop")
    for batch in DataLoader(sampler, batch_size=config.BATCH_SIZE):
        patches = batch["image"][tio.DATA].float().to(device)
        probabilities = pick_output(model(patches)).softmax(dim=1)
        aggregator.add_batch(probabilities.cpu(), batch[tio.LOCATION])
    return aggregator.get_output_tensor()


def chunk_ranges(n_slices):
    """(start, end) of each chunk, plus the wider (read_start, read_end) range that is predicted,
    so that every chunk has context of half a patch on both sides."""
    chunk, depth = config.PREDICT_CHUNK_SLICES, config.PATCH_SIZE[2]
    margin = depth // 2
    for start in range(0, n_slices, chunk):
        end = min(start + chunk, n_slices)
        read_start, read_end = max(0, start - margin), min(n_slices, end + margin)
        if read_end - read_start < depth:            # near the ends: make it at least one patch deep
            read_start = max(0, min(read_start, n_slices - depth))
            read_end = min(n_slices, read_start + depth)
        yield start, end, read_start, read_end


def predict_volume(model, image_path, output_path, device):
    nifti = nib.load(image_path)
    image = read_nifti(image_path, np.float32)
    if any(size < patch for size, patch in zip(image.shape, config.PATCH_SIZE)):
        raise ValueError(f"The volume {image.shape} is smaller than PATCH_SIZE {config.PATCH_SIZE}.")

    # Same preparation as in training: circular foreground mask, normalization, background set to 0
    mask = make_foreground_mask(image.shape)
    image = np.where(mask == 0, 0, normalize(image, mask)).astype(np.float32)

    print(f"{os.path.basename(image_path)}: {image.shape}")

    segmentation = np.zeros(image.shape, dtype=np.uint8)
    for start, end, read_start, read_end in chunk_ranges(image.shape[2]):
        probabilities = predict_chunk(model, image[:, :, read_start:read_end], device)
        labels = probabilities.argmax(dim=0).numpy().astype(np.uint8)
        segmentation[:, :, start:end] = labels[:, :, start - read_start:end - read_start]
        print(f"  slices {start}-{end - 1} done")

    segmentation[mask == 0] = 0   # nothing outside the field of view
    nib.save(nib.Nifti1Image(segmentation, nifti.affine), output_path)
    print(f"Saved: {output_path}")


def volume_name(filename):
    """'CC.nii.gz' -> 'CC',  'CF.nii' -> 'CF'."""
    for ending in (".nii.gz", ".nii"):
        if filename.endswith(ending):
            return filename[: -len(ending)]
    return None


def main():
    input_dir, output_dir = config.PREDICT_INPUT_DIR, config.PREDICT_OUTPUT_DIR
    weights_path = os.path.join(config.OUTPUT_DIR, f"{config.MODEL}_{config.LOSS}_best.pt")

    # Every .nii / .nii.gz file, except earlier predictions
    volumes = sorted(f for f in os.listdir(input_dir)
                     if volume_name(f) and not volume_name(f).endswith("_pred"))
    if not volumes:
        raise ValueError(f"No .nii or .nii.gz files found in {input_dir}")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights_path, device)
    print(f"Device: {device} | Model: {weights_path} | {len(volumes)} volumes")

    for filename in volumes:
        output_path = os.path.join(output_dir, f"{volume_name(filename)}_pred.nii.gz")
        predict_volume(model, os.path.join(input_dir, filename), output_path, device)


if __name__ == "__main__":
    main()