"""Mechanism analysis and representative demo sample exporter on unseen test speakers."""

import argparse
import json
import os
import numpy as np
import scipy.io.wavfile as wavfile
import torch

from src.attacks import RealWorldAttacks
from src.dataset import SpeechSegmentDataset
from src.metrics import compute_ber, compute_pesq, compute_snr
from src.stft_utils import stft_forward, stft_inverse
from train import build_models


BANDS = [
    ("0-1kHz", 0, 64),       # bins 0..63   (~0 - 1000 Hz)
    ("1-3.4kHz", 64, 218),   # bins 64..217 (~1000 - 3406 Hz)
    ("3.4-4kHz", 218, 256),  # bins 218..255 (~3406 - 4000 Hz)
    ("4-8kHz", 256, 513),    # bins 256..512 (~4000 - 8000 Hz)
]


def _save_wav16(path: str, wav_1d: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(wav_1d, -1.0, 1.0)
    wavfile.write(path, sr, (clipped * 32767.0).astype(np.int16))


@torch.no_grad()
def analyze(
    runs_dir: str,
    data_dir: str,
    num_clips: int = 100,
    demo_clips: int = 3,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SpeechSegmentDataset(data_dir=data_dir, watermark_len=128, max_segments=num_clips, seed=999)
    wavs = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    wms = torch.stack([ds[i][1] for i in range(len(ds))]).to(device)

    win = torch.hann_window(1024, periodic=True, device=device)
    orig_stft_mag = torch.stft(wavs.squeeze(1), n_fft=1024, hop_length=512, window=win, return_complex=True).abs()
    # Active-speech frame mask: frame RMS > 20% of clip RMS
    frame_rms = orig_stft_mag.pow(2).mean(dim=1).sqrt()  # [N, 65]
    clip_thresh = 0.25 * frame_rms.mean(dim=1, keepdim=True)
    active_mask = (frame_rms >= clip_thresh).unsqueeze(1)  # [N, 1, 65]

    band_results: dict[str, dict[str, float]] = {}
    loaded_models: dict[str, tuple[torch.nn.Module, torch.nn.Module]] = {}

    for var in ["A-V1", "A-V2", "B", "A-Plus"]:
        ckpt_path = os.path.join(runs_dir, var, "best.pt")
        if not os.path.exists(ckpt_path):
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        wm_len = ckpt.get("wm_len", 128)
        emb, det, _ = build_models(var, device, wm_len=wm_len)
        emb.load_state_dict(ckpt["embedder"])
        det.load_state_dict(ckpt["detector"])
        emb.eval()
        det.eval()
        loaded_models[var] = (emb, det)

        if var == "B":
            wm_wav = emb(wavs, wms)
        else:
            stft_in, rem = stft_forward(wavs)
            wm_wav = stft_inverse(emb(stft_in, wms), rem, length=wavs.shape[-1])

        diff = (wm_wav - wavs).squeeze(1)
        diff_spec = torch.stft(diff, n_fft=1024, hop_length=512, window=win, return_complex=True)
        diff_pow = diff_spec.abs().pow(2)  # [N, 513, 65]
        total_pow = diff_pow.sum(dim=(1, 2)).clamp(min=1e-12)

        stats: dict[str, float] = {
            "snr_db": round(compute_snr(wavs, wm_wav), 3),
            "pesq": round(compute_pesq(wavs[:32], wm_wav[:32]) or 0.0, 3),
        }
        for name, b0, b1 in BANDS:
            ratio = (diff_pow[:, b0:b1, :].sum(dim=(1, 2)) / total_pow).mean().item()
            stats[name] = round(100.0 * ratio, 2)

        active_ratio = (diff_pow * active_mask).sum(dim=(1, 2)) / total_pow
        stats["active_speech_energy_pct"] = round(100.0 * active_ratio.mean().item(), 2)
        stats["silence_energy_pct"] = round(100.0 - stats["active_speech_energy_pct"], 2)
        band_results[var] = stats

    band_out = os.path.join(runs_dir, "band_energy.json")
    with open(band_out, "w", encoding="utf-8") as f:
        json.dump(band_results, f, indent=2)
    print("Saved band energy analysis:", json.dumps(band_results, indent=2))

    demo_dir = os.path.join(runs_dir, "demo_samples")
    os.makedirs(demo_dir, exist_ok=True)
    demo_metrics: list[dict] = []
    sample_indices = [0, min(25, len(ds) - 1), min(60, len(ds) - 1)][:demo_clips]

    for idx_out, ds_idx in enumerate(sample_indices):
        clip_dir = os.path.join(demo_dir, f"clip{idx_out}")
        os.makedirs(clip_dir, exist_ok=True)
        w0 = wavs[ds_idx : ds_idx + 1]
        m0 = wms[ds_idx : ds_idx + 1]
        _save_wav16(os.path.join(clip_dir, "orig.wav"), w0.squeeze().cpu().numpy())

        bits_str = "".join(str(int(b)) for b in m0.squeeze().cpu().tolist())
        clip_info: dict = {"clip": f"clip{idx_out}", "dataset_idx": ds_idx, "watermark_bits": bits_str, "models": {}}

        for var, (emb, det) in loaded_models.items():
            if var == "B":
                wm_w = emb(w0, m0)
            else:
                stft_in, rem = stft_forward(w0)
                wm_w = stft_inverse(emb(stft_in, m0), rem, length=w0.shape[-1])

            tag = var.replace("-", "")
            _save_wav16(os.path.join(clip_dir, f"wm_{tag}.wav"), wm_w.squeeze().cpu().numpy())

            def _det_ber(x_wav: torch.Tensor) -> float:
                lg = det(x_wav) if var == "B" else det(stft_forward(x_wav)[0])
                return round(100.0 * compute_ber(lg, m0), 2)

            opus24 = RealWorldAttacks.apply(wm_w, "opus_24k")
            mp3_32 = RealWorldAttacks.apply(wm_w, "mp3_32k")
            shift64 = RealWorldAttacks.apply(wm_w, "shift_64")

            if var in ("A-V2", "A-Plus"):
                _save_wav16(os.path.join(clip_dir, f"wm_{tag}_opus24k.wav"), opus24.squeeze().cpu().numpy())
                _save_wav16(os.path.join(clip_dir, f"wm_{tag}_shift64.wav"), shift64.squeeze().cpu().numpy())

            clip_info["models"][var] = {
                "snr_db": round(compute_snr(w0, wm_w), 2),
                "pesq": round(compute_pesq(w0, wm_w) or 0.0, 3),
                "ber_clean_pct": _det_ber(wm_w),
                "ber_opus24k_pct": _det_ber(opus24),
                "ber_mp3_32k_pct": _det_ber(mp3_32),
                "ber_shift64_pct": _det_ber(shift64),
            }
        demo_metrics.append(clip_info)

    with open(os.path.join(demo_dir, "demo_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(demo_metrics, f, indent=2)
    print(f"Saved {len(demo_metrics)} demo sample clips to {demo_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--data_dir", required=True)
    args = parser.parse_args()
    analyze(args.runs_dir, args.data_dir)
