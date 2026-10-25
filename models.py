"""The four networks and the three loss functions."""

import torch.nn as nn
from monai.losses import GeneralizedDiceFocalLoss, GeneralizedDiceLoss
from monai.networks.nets import SegResNetVAE, SwinUNETR

import config
from networks.attention_unet import AttentionUNet
from networks.unet import UNet


def get_model():
    name, n = config.MODEL, config.NUM_CLASSES
    if name == "unet":
        return UNet(spatial_dims=3, in_channels=1, out_channels=n,
                    features=(64, 128, 256, 512, 1024, 64), dropout=0.2)
    if name == "attention_unet":
        return AttentionUNet(spatial_dims=3, in_channels=1, out_channels=n,
                             features=(64, 128, 256, 512, 1024, 64), dropout=0.2)
    if name == "swinunetr":
        return SwinUNETR(spatial_dims=3, in_channels=1, out_channels=n, feature_size=72,
                         depths=(2, 2, 2, 2), num_heads=(6, 12, 24, 48), norm_name="instance",
                         drop_rate=0.2, attn_drop_rate=0.2, dropout_path_rate=0.0,
                         normalize=True, use_checkpoint=True, downsample="merging", use_v2=False)
    if name == "segresnet":
        return SegResNetVAE(input_image_size=config.PATCH_SIZE, vae_estimate_std=True, vae_nz=512,
                            spatial_dims=3, init_filters=64, act=("LEAKYRELU", {"inplace": True}),
                            norm="INSTANCE", dropout_prob=0.2, in_channels=1, out_channels=n,
                            use_conv_final=True, blocks_down=(1, 3, 3, 3, 4),
                            blocks_up=(3, 3, 3, 1), upsample_mode="deconv")
    raise ValueError(f"Unknown model: {name}")


def pick_output(output):
    """Some models return a list; then use output[N_DIM]. Otherwise use the output as is."""
    if isinstance(output, (list, tuple)):
        return output[config.N_DIM]
    return output


def get_loss():
    """Return a function loss(logits, labels)."""
    if config.LOSS == "CE":
        ce = nn.CrossEntropyLoss()
        return lambda logits, labels: ce(logits, labels[:, 0].long())

    if config.LOSS == "GDL":
        dice = GeneralizedDiceLoss(include_background=False, to_onehot_y=True, softmax=False)
    elif config.LOSS == "GDFL":
        dice = GeneralizedDiceFocalLoss(include_background=False, to_onehot_y=True, softmax=False,
                                        lambda_gdl=0.5, lambda_focal=0.5)
    else:
        raise ValueError(f"Unknown loss: {config.LOSS}")
    return lambda logits, labels: dice(logits.softmax(dim=1), labels)
