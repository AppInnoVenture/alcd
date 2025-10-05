%%writefile /kaggle/working/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class UNetResNet18(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Load ResNet18 encoder (with or without ImageNet weights)
        if pretrained:
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            resnet = models.resnet18(weights=None)

        # Encoder layers
        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.enc1 = resnet.layer1
        self.enc2 = resnet.layer2
        self.enc3 = resnet.layer3
        self.enc4 = resnet.layer4

        # Center (bottleneck)
        self.center = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.up4 = self._make_decoder_block(512, 256)
        self.up3 = self._make_decoder_block(256, 128)
        self.up2 = self._make_decoder_block(128, 64)
        self.up1 = self._make_decoder_block(64, 64)

        # Final layer
        self.final = nn.Conv2d(64, 1, kernel_size=1)

        self._initialize_decoder_weights()

    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

    def _initialize_decoder_weights(self):
        for m in [self.center, self.up4, self.up3, self.up2, self.up1, self.final]:
            for module in m.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x0 = self.enc0(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        center = self.center(x4)

        d4 = self.up4(center) + x3
        d3 = self.up3(d4) + x2
        d2 = self.up2(d3) + x1
        d1 = self.up1(d2)

        out = self.final(d1)
        out = F.interpolate(out, size=(512, 512), mode="bilinear", align_corners=False)
        return out



