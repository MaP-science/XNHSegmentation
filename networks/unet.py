# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Mahsa Amirrashedi (2026): 
# Added deep supervision (one output layer per decoder level) to MONAI's BasicUNet.
# Changed the default feature channels to (64, 128, 256, 512, 1024, 64).
 
"""U-Net with deep supervision.
 
MONAI's BasicUNet (https://github.com/Project-MONAI/MONAI, Apache License 2.0) with one change:
instead of one output, there is an output layer at every decoder level (deep supervision).
 
The forward pass returns a list of 4 outputs, from coarsest to finest resolution:
    output[0]: 1/8 of the input size
    output[1]: 1/4
    output[2]: 1/2
    output[3]: full size  <- the final segmentation
"""

import torch.nn as nn
from monai.networks.layers.factories import Conv
from monai.networks.nets.basic_unet import Down, TwoConv, UpCat


class UNet(nn.Module):
    def __init__(
        self,
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        features=(64, 128, 256, 512, 1024, 64),
        act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
        norm=("instance", {"affine": True}),
        bias=True,
        dropout=0.0,
        upsample="deconv",
    ):
        super().__init__()
        f = features
        args = (act, norm, bias, dropout)

        # Encoder
        self.conv_0 = TwoConv(spatial_dims, in_channels, f[0], *args)
        self.down_1 = Down(spatial_dims, f[0], f[1], *args)
        self.down_2 = Down(spatial_dims, f[1], f[2], *args)
        self.down_3 = Down(spatial_dims, f[2], f[3], *args)
        self.down_4 = Down(spatial_dims, f[3], f[4], *args)

        # Decoder
        self.upcat_4 = UpCat(spatial_dims, f[4], f[3], f[3], *args, upsample)
        self.upcat_3 = UpCat(spatial_dims, f[3], f[2], f[2], *args, upsample)
        self.upcat_2 = UpCat(spatial_dims, f[2], f[1], f[1], *args, upsample)
        self.upcat_1 = UpCat(spatial_dims, f[1], f[0], f[5], *args, upsample, halves=False)

        # One output layer per decoder level (deep supervision)
        conv = Conv[Conv.CONV, spatial_dims]
        self.final_conv_4 = conv(f[3], out_channels, kernel_size=1)
        self.final_conv_3 = conv(f[2], out_channels, kernel_size=1)
        self.final_conv_2 = conv(f[1], out_channels, kernel_size=1)
        self.final_conv_1 = conv(f[5], out_channels, kernel_size=1)

    def forward(self, x):
        x0 = self.conv_0(x)
        x1 = self.down_1(x0)
        x2 = self.down_2(x1)
        x3 = self.down_3(x2)
        x4 = self.down_4(x3)

        u4 = self.upcat_4(x4, x3)
        u3 = self.upcat_3(u4, x2)
        u2 = self.upcat_2(u3, x1)
        u1 = self.upcat_1(u2, x0)

        return [self.final_conv_4(u4), self.final_conv_3(u3),
                self.final_conv_2(u2), self.final_conv_1(u1)]
