"""Model A (STFT-domain 2D U-Net) and Model B (Time-domain 1D U-Net) for A077."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _lecun_normal_init(module: nn.Module) -> None:
    """Apply LeCun normal initialization (std = sqrt(1 / fan_in)) for SELU layers."""
    if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
        std = math.sqrt(1.0 / max(1, fan_in))
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class _DownBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int | tuple[int, int] = 2):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_dropout: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(out_ch),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModelAEmbedder(nn.Module):
    """STFT-domain U-Net Embedder (Paper Section 3.1.1, Table 1)."""

    def __init__(self, watermark_len: int = 512):
        super().__init__()
        self.watermark_len = watermark_len
        if watermark_len % 32 != 0:
            raise ValueError(f"watermark_len must be divisible by 32, got {watermark_len}")
        self.spatial_wm_ch = watermark_len // 32

        # Encoder: [B, 2, 512, 64] -> [B, 256, 16, 2]
        self.enc1 = _DownBlock2d(2, 16)
        self.enc2 = _DownBlock2d(16, 32)
        self.enc3 = _DownBlock2d(32, 64)
        self.enc4 = _DownBlock2d(64, 128)
        self.enc5 = _DownBlock2d(128, 256)

        # Bottleneck fusion: concatenate global tiled watermark + spatial-frequency addressed watermark
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256 + watermark_len + self.spatial_wm_ch, 256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Decoder with U-Net skip concatenations after each ConvTranspose2d
        self.up1 = _UpBlock2d(256, 128, use_dropout=True)       # cat enc4 (128) -> 256
        self.up2 = _UpBlock2d(256, 64, use_dropout=True)        # cat enc3 (64)  -> 128
        self.up3 = _UpBlock2d(128, 32, use_dropout=True)        # cat enc2 (32)  -> 64
        self.up4 = _UpBlock2d(64, 16, use_dropout=False)        # cat enc1 (16)  -> 32
        self.up5 = _UpBlock2d(32, 8, use_dropout=False)         # -> [B, 8, 512, 64]

        self.out_conv = nn.Conv2d(10, 2, kernel_size=5, stride=1, padding=2)
        with torch.no_grad():
            self.out_conv.weight[:, :8].mul_(0.05)
            self.out_conv.weight[:, 8:10].zero_()
            self.out_conv.weight[0, 8, 2, 2] = 0.25
            self.out_conv.weight[1, 9, 2, 2] = 0.25
            if self.out_conv.bias is not None:
                self.out_conv.bias.zero_()

    def forward(self, stft_2ch: torch.Tensor, watermark: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(stft_2ch)  # [B, 16, 256, 32]
        e2 = self.enc2(e1)        # [B, 32, 128, 16]
        e3 = self.enc3(e2)        # [B, 64, 64, 8]
        e4 = self.enc4(e3)        # [B, 128, 32, 4]
        e5 = self.enc5(e4)        # [B, 256, 16, 2]

        wm_in = 2.0 * watermark - 1.0
        wm_tiled = wm_in.view(-1, self.watermark_len, 1, 1).expand(-1, -1, e5.shape[2], e5.shape[3])
        wm_spatial = wm_in.view(-1, self.spatial_wm_ch, e5.shape[2], e5.shape[3])
        b = self.bottleneck(torch.cat([e5, wm_tiled, wm_spatial], dim=1))

        d1 = torch.cat([self.up1(b), e4], dim=1)
        d2 = torch.cat([self.up2(d1), e3], dim=1)
        d3 = torch.cat([self.up3(d2), e2], dim=1)
        d4 = torch.cat([self.up4(d3), e1], dim=1)
        d5 = self.up5(d4)
        # 512 bits -> 64 super-bands x 2 channels x 4 bins = [B, 2, 256, 64] in 0-4 kHz
        n_bands = 64
        bits_per_band = self.watermark_len // (2 * n_bands)
        wm_band = (
            wm_in.view(-1, n_bands, 2, bits_per_band)
            .permute(0, 2, 1, 3)
            .reshape(-1, 2, n_bands * bits_per_band, 1)
        )
        if wm_band.shape[2] != 256:
            wm_band = F.interpolate(wm_band, size=(256, stft_2ch.shape[3]), mode="nearest")
        else:
            wm_band = wm_band.expand(-1, 2, 256, stft_2ch.shape[3])
        wm_freq = torch.zeros(
            (stft_2ch.shape[0], 2, stft_2ch.shape[2], stft_2ch.shape[3]),
            device=stft_2ch.device,
            dtype=stft_2ch.dtype,
        )
        wm_freq[:, :, :256, :] = wm_band
        return stft_2ch + self.out_conv(torch.cat([d5, wm_freq], dim=1))


class ModelADetector(nn.Module):
    """STFT-domain 6-block Conv2d Detector with in-band frequency-aligned readout (Paper Section 3.2.1)."""

    def __init__(self, watermark_len: int = 512):
        super().__init__()
        self.watermark_len = watermark_len
        if watermark_len % 64 != 0:
            raise ValueError(f"watermark_len must be divisible by 64, got {watermark_len}")
        self.bits_per_band = watermark_len // 64
        self.features = nn.Sequential(
            _DownBlock2d(2, 32, kernel_size=5, stride=(2, 2)),    # -> [B, 32, 256, 32]
            _DownBlock2d(32, 32, kernel_size=5, stride=(2, 2)),   # -> [B, 32, 128, 16]
            _DownBlock2d(32, 64, kernel_size=5, stride=(1, 2)),   # -> [B, 64, 128, 8]
            _DownBlock2d(64, 64, kernel_size=5, stride=(1, 2)),   # -> [B, 64, 128, 4]
            _DownBlock2d(64, 128, kernel_size=5, stride=(1, 2)),  # -> [B, 128, 128, 2]
            _DownBlock2d(128, 128, kernel_size=5, stride=(1, 2)), # -> [B, 128, 128, 1]
        )
        self.head = nn.Conv2d(128, self.bits_per_band, kernel_size=(3, 1), padding=(1, 0))

    def forward(self, stft_2ch: torch.Tensor) -> torch.Tensor:
        feat = self.features(stft_2ch)  # [B, 128, 128, 1]
        feat_inband = feat[:, :, :64, :]  # [B, 128, 64, 1] covering 0-4 kHz
        out = self.head(feat_inband).permute(0, 2, 1, 3)  # [B, 64, bits_per_band, 1]
        return out.flatten(1)


class _DownBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad),
            nn.SELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int, use_dropout: bool = True):
        super().__init__()
        pad = kernel_size // 2
        layers: list[nn.Module] = [
            nn.ConvTranspose1d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=pad,
                output_padding=stride - 1,
            ),
            nn.SELU(inplace=True),
        ]
        if use_dropout:
            layers.append(nn.AlphaDropout(0.4))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModelBEmbedder(nn.Module):
    """Time-domain 1D U-Net Embedder with SELU + AlphaDropout (Paper Section 3.1.2, Table 1)."""

    def __init__(self, watermark_len: int = 128):
        super().__init__()
        self.watermark_len = watermark_len

        # Encoder: [B, 1, 32768] -> [B, 256, 128]
        self.enc1 = _DownBlock1d(1, 16, kernel_size=41, stride=8)     # -> 4096
        self.enc2 = _DownBlock1d(16, 32, kernel_size=21, stride=4)    # -> 1024
        self.enc3 = _DownBlock1d(32, 64, kernel_size=21, stride=2)    # -> 512
        self.enc4 = _DownBlock1d(64, 128, kernel_size=21, stride=2)   # -> 256
        self.enc5 = _DownBlock1d(128, 256, kernel_size=21, stride=2)  # -> 128

        # Bottleneck fusion (paper Section 3.1.2 specifies kernel 9, stride 1, 256 filters)
        self.bottleneck = nn.Sequential(
            nn.Conv1d(256 + watermark_len, 256, kernel_size=9, stride=1, padding=4),
            nn.SELU(inplace=True),
        )

        # Decoder with skip connections
        self.up1 = _UpBlock1d(256, 128, kernel_size=21, stride=2, use_dropout=True)   # cat enc4 -> 256
        self.up2 = _UpBlock1d(256, 64, kernel_size=21, stride=2, use_dropout=True)    # cat enc3 -> 128
        self.up3 = _UpBlock1d(128, 32, kernel_size=21, stride=2, use_dropout=True)    # cat enc2 -> 64
        self.up4 = _UpBlock1d(64, 16, kernel_size=21, stride=4, use_dropout=False)    # cat enc1 -> 32
        self.up5 = _UpBlock1d(32, 8, kernel_size=21, stride=8, use_dropout=False)     # -> 32768

        self.out_conv = nn.Conv1d(9, 1, kernel_size=41, stride=1, padding=20)
        self.out_act = nn.Tanh()

        self.apply(_lecun_normal_init)
        nn.init.xavier_uniform_(self.out_conv.weight)
        with torch.no_grad():
            self.out_conv.weight[:, :8].mul_(0.1)
            self.out_conv.weight[:, 8].zero_()
            self.out_conv.weight[0, 8, 20] = 0.25
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, wav: torch.Tensor, watermark: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(wav)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        wm_in = 2.0 * watermark - 1.0
        wm = wm_in.view(-1, self.watermark_len, 1).expand(-1, -1, e5.shape[2])
        b = self.bottleneck(torch.cat([e5, wm], dim=1))

        d1 = torch.cat([self.up1(b), e4], dim=1)
        d2 = torch.cat([self.up2(d1), e3], dim=1)
        d3 = torch.cat([self.up3(d2), e2], dim=1)
        d4 = torch.cat([self.up4(d3), e1], dim=1)
        d5 = self.up5(d4)
        wm_time = F.interpolate(wm_in.unsqueeze(1), size=wav.shape[2], mode="nearest")
        return torch.clamp(wav + 0.25 * self.out_act(self.out_conv(torch.cat([d5, wm_time], dim=1))), -1.0, 1.0)


class ModelBDetector(nn.Module):
    """Time-domain 1D Conv Detector with SELU and time-aligned local readout (Paper Section 3.2.2)."""

    def __init__(self, watermark_len: int = 128):
        super().__init__()
        self.watermark_len = watermark_len
        if watermark_len % 64 != 0:
            raise ValueError(f"watermark_len must be divisible by 64, got {watermark_len}")
        self.bits_per_slot = watermark_len // 64
        self.features = nn.Sequential(
            _DownBlock1d(1, 32, kernel_size=41, stride=8),    # -> [B, 32, 4096]
            _DownBlock1d(32, 32, kernel_size=21, stride=4),   # -> [B, 32, 1024]
            _DownBlock1d(32, 64, kernel_size=21, stride=2),   # -> [B, 64, 512]
            _DownBlock1d(64, 64, kernel_size=11, stride=2),   # -> [B, 64, 256]
            _DownBlock1d(64, 128, kernel_size=11, stride=2),  # -> [B, 128, 128]
            _DownBlock1d(128, 128, kernel_size=9, stride=2),  # -> [B, 128, 64]
        )
        self.head = nn.Conv1d(128, self.bits_per_slot, kernel_size=3, padding=1)
        self.apply(_lecun_normal_init)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        feat = self.features(wav)  # [B, 128, 64]
        out = self.head(feat).permute(0, 2, 1)  # [B, 64, bits_per_slot]
        return out.flatten(1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
