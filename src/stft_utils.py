"""STFT/iSTFT utilities for Model A (16 kHz, 32768-sample segments -> 512x64x2)."""

import torch


def _get_hann_window(n_fft: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, device=device, dtype=dtype)


def stft_forward(
    wav: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Compute STFT and extract the [B, 2, 512, 64] real/imag tensor for Model A.

    Args:
        wav: Waveform tensor of shape [B, T] or [B, 1, T] with T = 32768.
        n_fft: FFT window size (1024 per paper Section 3.1.1).
        hop_length: Hop size (512 per paper Section 3.1.1).

    Returns:
        stft_2ch: Tensor of shape [B, 2, 512, 64] (channel 0 = real, channel 1 = imag).
        remainder: Tuple (nyquist_bin, last_frame) needed for exact iSTFT reconstruction:
            - nyquist_bin: complex tensor of shape [B, 1, 64] (frequency bin 512, frames 0..63)
            - last_frame: complex tensor of shape [B, 513, 1] (all 513 bins, frame 64)
    """
    if wav.dim() == 3:
        wav = wav.squeeze(1)
    if wav.dim() != 2:
        raise ValueError(f"Expected wav shape [B, T] or [B, 1, T], got {tuple(wav.shape)}")

    window = _get_hann_window(n_fft, wav.device, wav.dtype)
    # Complex STFT shape: [B, 513, 65] for T=32768, n_fft=1024, hop_length=512, center=True
    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    if spec.shape[-2] != 513 or spec.shape[-1] != 65:
        raise ValueError(
            f"Expected STFT shape [B, 513, 65] for 32768 samples, got {tuple(spec.shape)}"
        )

    core = spec[:, :512, :64]
    stft_2ch = torch.stack([core.real, core.imag], dim=1)  # [B, 2, 512, 64]
    nyquist_bin = spec[:, 512:513, :64]
    last_frame = spec[:, :, 64:65]
    return stft_2ch, (nyquist_bin, last_frame)


def stft_inverse(
    stft_2ch: torch.Tensor,
    remainder: tuple[torch.Tensor, torch.Tensor],
    length: int = 32768,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> torch.Tensor:
    """Reconstruct time-domain waveform [B, 1, T] from [B, 2, 512, 64] and remainder.

    Preserves full autograd flow through the real/imag channels of stft_2ch.
    """
    if stft_2ch.dim() != 4 or stft_2ch.shape[1:] != (2, 512, 64):
        raise ValueError(f"Expected stft_2ch shape [B, 2, 512, 64], got {tuple(stft_2ch.shape)}")

    nyquist_bin, last_frame = remainder
    core_complex = torch.complex(stft_2ch[:, 0], stft_2ch[:, 1])  # [B, 512, 64]
    spec_513_64 = torch.cat([core_complex, nyquist_bin], dim=1)  # [B, 513, 64]
    spec_full = torch.cat([spec_513_64, last_frame], dim=2)  # [B, 513, 65]

    window = _get_hann_window(n_fft, stft_2ch.device, stft_2ch.dtype)
    wav = torch.istft(
        spec_full,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        normalized=False,
        onesided=True,
        length=length,
    )
    return wav.unsqueeze(1)
