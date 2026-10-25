"""Quick check that everything runs, using small fake data (no real data needed).

Run:  python test_setup.py
It tests the data pipeline, all 4 models with all 3 losses, and one short training run.
"""

import os
import tempfile

import nibabel as nib
import numpy as np
import torch

import config
import train
from data import get_loaders
from models import get_loss, get_model, pick_output


def make_fake_data(folder):
    """Write small random volumes with the same file names as the real data."""
    rng = np.random.default_rng(0)
    shape = (80, 80, 256)
    for info in config.VOLUMES.values():
        image = rng.random(shape, dtype=np.float32)
        label = rng.integers(0, config.NUM_CLASSES, shape).astype(np.uint8)
        mask = np.zeros(shape, np.uint8)
        mask[8:72, 8:72, :] = 1
        for key, array in [("image", image), ("label", label), ("mask", mask)]:
            nib.save(nib.Nifti1Image(array, np.eye(4)), os.path.join(folder, info[key]))


def use_small_settings(folder):
    config.DATA_DIR = folder + os.sep
    config.OUTPUT_DIR = os.path.join(folder, "results")
    config.PATCH_SIZE = (64, 64, 64)   # the smallest size all 4 models accept
    config.CHUNK_SIZE, config.CHUNK_STEP = 64, 32
    config.SAMPLES_PER_VOLUME, config.QUEUE_LENGTH, config.BATCH_SIZE = 2, 8, 1
    config.NUM_EPOCHS = 1


def set_model(name):
    config.MODEL = name
    config.N_DIM = 0 if name == "segresnet" else 3
    config.DEEP_SUPERVISION = name in ("unet", "attention_unet")


def check_model(name, batch, device):
    set_model(name)
    model = get_model().to(device)
    images, labels = train.get_batch(batch, device)

    # The prediction must have one channel per class and the same size as the patch
    model.eval()
    with torch.no_grad():
        prediction = pick_output(model(images))
    expected = (images.shape[0], config.NUM_CLASSES, *config.PATCH_SIZE)
    assert tuple(prediction.shape) == expected, f"{name}: got {tuple(prediction.shape)}, expected {expected}"

    # Every loss must work for training (with backward) and validation
    for loss_name in ["CE", "GDL", "GDFL"]:
        config.LOSS = loss_name
        loss_fn = get_loss()
        model.train()
        loss = train.compute_loss(model, images, labels, loss_fn)
        loss.backward()
        model.eval()
        with torch.no_grad():
            val_loss = train.compute_loss(model, images, labels, loss_fn)
        print(f"  {name:15s} {loss_name:5s} train loss {loss.item():.3f} | val loss {val_loss.item():.3f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as folder:
        make_fake_data(folder)
        use_small_settings(folder)

        print("1. Data pipeline")
        train_loader, _ = get_loaders()
        batch = next(iter(train_loader))
        print(f"  batch of images: {tuple(batch['image']['data'].shape)}")

        print("2. Models and losses")
        for name in ["unet", "attention_unet", "segresnet", "swinunetr"]:
            check_model(name, batch, device)

        print("3. One short training run")
        set_model("unet")
        config.LOSS = "GDFL"
        train.main()

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
