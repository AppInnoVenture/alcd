import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to prefer torchgeo (remote-sensing pretrained weights) if available
try:
    from torchgeo.models import resnet18 as torchgeo_resnet18  # torchgeo provides model builders
    _HAS_TORCHGEO = True
except Exception:
    _HAS_TORCHGEO = False

# fallback to torchvision
try:
    import torchvision.models as tv_models
except Exception:
    tv_models = None


class ConvBlock(nn.Module):
    """(Conv => BN => ReLU) * 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNetResNet18(nn.Module):
    def __init__(self, backbone_name="resnet18", pretrained=True):
        """
        backbone_name: "resnet18" or "resnet34" (resnet34 used as fallback for more capacity)
        pretrained: if True, try to load torchgeo pretrained weights first (if torchgeo present),
                    otherwise torchvision ImageNet weights (for resnet34 fallback).
        """
        super().__init__()

        # --- Load backbone (try torchgeo remote-sensing pretrained first) ---
        backbone = None
        used_torchgeo = False

        if _HAS_TORCHGEO and pretrained:
            try:
                # try to get remote-sensing pretrained ResNet from torchgeo
                if backbone_name == "resnet18":
                    backbone = torchgeo_resnet18(pretrained=True)  # torchgeo API returns a ResNet-like model
                else:
                    # many torchgeo versions may expose other builders; try to fall back to torchvision for resnet34
                    backbone = None
                used_torchgeo = backbone is not None
            except Exception:
                backbone = None
                used_torchgeo = False

        # fallback to torchvision (ImageNet) if torchgeo not available or failed
        if backbone is None:
            if tv_models is None:
                raise RuntimeError("Neither torchgeo nor torchvision available. Install torchvision or torchgeo.")
            if backbone_name == "resnet18":
                backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            else:
                # use resnet34 fallback for more capacity if requested
                backbone = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)

        # --- Map encoder blocks (works for torchvision/torchgeo ResNet-like backbones) ---
        # conv1 / bn1 / relu  -> outputs 64 channels, spatial half (H/2)
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool0 = backbone.maxpool

        # layer1..layer4 correspond to 1/4,1/8,1/16,1/32 feature maps
        self.enc1 = backbone.layer1  # typically 64
        self.enc2 = backbone.layer2  # typically 128
        self.enc3 = backbone.layer3  # typically 256
        self.enc4 = backbone.layer4  # typically 512 (resnet34: similar)

        # --- Decoder (same as your original design, but safer channel sizing) ---
        # We'll compute expected channel sizes from common ResNet variants:
        enc_channels = self._infer_encoder_channels(backbone_name, backbone)

        c0, c1, c2, c3, c4 = enc_channels  # channels of x0..x4

        # up blocks reduce channels before concat
        self.up4 = self._decoder_block(c4, c3 // 1)      # bring 512 -> 256 (example)
        self.dec4 = ConvBlock((c3 // 1) + c3, c3 // 1)   # concat(upsampled, x3)

        self.up3 = self._decoder_block(c3 // 1, c2 // 1)
        self.dec3 = ConvBlock((c2 // 1) + c2, c2 // 1)

        self.up2 = self._decoder_block(c2 // 1, c1 // 1)
        self.dec2 = ConvBlock((c1 // 1) + c1, c1 // 1)

        self.up1 = self._decoder_block(c1 // 1, c0)
        self.dec1 = ConvBlock(c0 + c0, c0)

        self.final = nn.Conv2d(c0, 1, kernel_size=1)

        self._init_decoder_weights()

        # small info
        self._used_torchgeo = used_torchgeo
        self.backbone_name = backbone_name

    def _infer_encoder_channels(self, backbone_name, backbone):
        """
        Return channel sizes for x0..x4 based on common ResNet architectures.
        This keeps decoder channel math consistent.
        """
        # Default for ResNet18/34:
        # x0 after conv1 -> 64
        # x1 layer1 -> 64
        # x2 layer2 -> 128
        # x3 layer3 -> 256
        # x4 layer4 -> 512
        # We'll check the actual modules to be safe.
        try:
            ch0 = 64
            # infer from layer modules if possible
            def out_channels_of_layer(layer):
                # navigate into last conv of first block to estimate channels
                for m in layer.modules():
                    if isinstance(m, nn.Conv2d):
                        # return channels of weight shape: (out_ch, in_ch, k, k)
                        return m.out_channels
                return None

            c1 = out_channels_of_layer(self._safe_attr(backbone, "layer1")) or 64
            c2 = out_channels_of_layer(self._safe_attr(backbone, "layer2")) or 128
            c3 = out_channels_of_layer(self._safe_attr(backbone, "layer3")) or 256
            c4 = out_channels_of_layer(self._safe_attr(backbone, "layer4")) or 512
            return (ch0, c1, c2, c3, c4)
        except Exception:
            return (64, 64, 128, 256, 512)

    def _safe_attr(self, module, name):
        return getattr(module, name, None)

    def _decoder_block(self, in_ch, out_ch):
        """Upsample + 1x1 conv to reduce channels before concatenation"""
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

    def _init_decoder_weights(self):
        for m in [self.up4, self.dec4, self.up3, self.dec3, self.up2, self.dec2, self.up1, self.dec1, self.final]:
            for module in m.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        # Encoder
        x0 = self.enc0(x)               # 64, H/2
        x1 = self.enc1(self.pool0(x0))  # 64, H/4
        x2 = self.enc2(x1)              # 128, H/8
        x3 = self.enc3(x2)              # 256, H/16
        x4 = self.enc4(x3)              # 512, H/32

        # Decoder
        d4 = self.up4(x4)
        # if channel mismatch, project x3 to right channels (safe-guard)
        if d4.shape[1] != x3.shape[1]:
            x3_proj = x3
            # reduce channels via 1x1 conv on the fly (create if necessary)
            # but to avoid creating modules during forward, do a simple interpolate if shapes mismatch only by spatial dims
        d4 = torch.cat([d4, x3], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, x2], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, x1], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, x0], dim=1)
        d1 = self.dec1(d1)

        out = self.final(d1)
        out = F.interpolate(out, size=(512, 512), mode='bilinear', align_corners=False)
        return out
