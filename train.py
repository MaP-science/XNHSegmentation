"""Train a segmentation model. All settings are in config.py."""

import csv
import os
import time

import torch
import torch.nn.functional as F
import torchio as tio
from torch.optim.lr_scheduler import PolynomialLR

import config
from data import get_loaders
from models import get_loss, get_model, pick_output


def get_batch(batch, device):
    images = batch["image"][tio.DATA].float().to(device)
    labels = batch["label"][tio.DATA].float().to(device)
    return images, labels


def deep_supervision_loss(outputs, labels, loss_fn):
    """Loss on every output, each compared with labels resized to its size, then a weighted mean."""
    weights = config.DEEP_SUPERVISION_WEIGHTS
    total = 0.0
    for weight, output in zip(weights, outputs):
        target = F.interpolate(labels, size=output.shape[2:], mode="nearest")
        total = total + weight * loss_fn(output, target)
    return total / sum(weights)


def compute_loss(model, images, labels, loss_fn):
    outputs = model(images)

    # Deep supervision is used for training only; validation uses the final output
    if config.DEEP_SUPERVISION and model.training:
        return deep_supervision_loss(outputs, labels, loss_fn)

    prediction = pick_output(outputs)
    if prediction.shape[2:] != labels.shape[2:]:
        raise ValueError(f"Prediction size {tuple(prediction.shape[2:])} does not match the labels "
                         f"{tuple(labels.shape[2:])}. Check N_DIM in config.py.")
    loss = loss_fn(prediction, labels)
    # SegResNetVAE also returns a VAE loss while training (outputs[1])
    if config.MODEL == "segresnet" and model.training:
        loss = (loss + config.VAE_WEIGHT * outputs[1]) / (1 + config.VAE_WEIGHT)
    return loss


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total = 0.0
    for batch in loader:
        images, labels = get_batch(batch, device)
        optimizer.zero_grad()
        loss = compute_loss(model, images, labels, loss_fn)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    for batch in loader:
        images, labels = get_batch(batch, device)
        total += compute_loss(model, images, labels, loss_fn).item()
    return total / len(loader)


def main():
    if config.DEEP_SUPERVISION and config.MODEL not in ("unet", "attention_unet"):
        raise ValueError("DEEP_SUPERVISION only works with 'unet' and 'attention_unet'.")

    # unet handles any size; the other models need sizes divisible by these numbers
    divisor = {"attention_unet": 16, "segresnet": 32, "swinunetr": 32}.get(config.MODEL, 1)
    smallest = 64 if config.MODEL in ("segresnet", "swinunetr") else 16
    if any(side % divisor != 0 or side < smallest for side in config.PATCH_SIZE):
        raise ValueError(f"For {config.MODEL}, each side of PATCH_SIZE must be at least {smallest} "
                         f"and divisible by {divisor}, got {config.PATCH_SIZE}.")

    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    run_name = f"{config.MODEL}_{config.LOSS}"
    print(f"Device: {device} | Model: {config.MODEL} | Loss: {config.LOSS}")

    train_loader, val_loader = get_loaders()
    model = get_model().to(device)
    loss_fn = get_loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = PolynomialLR(optimizer, total_iters=config.NUM_EPOCHS, power=config.LR_POWER)

    best_val, epochs_without_improvement = float("inf"), 0
    log_path = os.path.join(config.OUTPUT_DIR, f"{run_name}_losses.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])

    start = time.time()
    for epoch in range(config.NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        print(f"Epoch {epoch}: train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss])

        # Save the best model; stop early if validation stops improving
        if val_loss < best_val:
            best_val, epochs_without_improvement = val_loss, 0
            torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, f"{run_name}_best.pt"))
        elif epoch > config.EARLY_STOP_START:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.PATIENCE:
                print(f"No improvement for {config.PATIENCE} epochs. Stopping early.")
                break

    torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, f"{run_name}_last.pt"))
    print(f"Done in {time.time() - start:.0f} s. Results saved in {config.OUTPUT_DIR}")

if __name__ == "__main__":
    main()