"""Evaluation metrics for speech watermarking: SNR, BER, and PESQ."""

import numpy as np
import torch


def compute_snr(orig: torch.Tensor, watermarked: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute Signal-to-Noise Ratio in dB across a batch."""
    orig_f = orig.detach().float()
    wm_f = watermarked.detach().float()
    noise = orig_f - wm_f
    sig_pow = torch.sum(orig_f ** 2, dim=-1).clamp(min=eps)
    noise_pow = torch.sum(noise ** 2, dim=-1).clamp(min=eps)
    snr_db = 10.0 * torch.log10(sig_pow / noise_pow)
    return float(snr_db.mean().item())


def compute_ber(pred_logits: torch.Tensor, target_bits: torch.Tensor) -> float:
    """Compute Bit Error Rate (fraction in [0, 1]) from raw detector logits."""
    preds = (torch.sigmoid(pred_logits.detach()) >= 0.5).to(target_bits.dtype)
    errors = (preds != target_bits.detach()).float().mean()
    return float(errors.item())


def compute_pesq(
    orig: torch.Tensor, watermarked: torch.Tensor, sr: int = 16000
) -> float | None:
    """Compute wideband PESQ score if `pesq` package is installed; otherwise return None."""
    try:
        from pesq import pesq as pesq_fn
    except ImportError:
        return None

    orig_np = orig.detach().cpu().squeeze(1).numpy().astype(np.float32)
    wm_np = watermarked.detach().cpu().squeeze(1).numpy().astype(np.float32)
    mode = "wb" if sr == 16000 else "nb"
    scores = []
    for ref, deg in zip(orig_np, wm_np):
        try:
            scores.append(float(pesq_fn(sr, ref, deg, mode)))
        except Exception:
            continue
    return float(np.mean(scores)) if scores else None
