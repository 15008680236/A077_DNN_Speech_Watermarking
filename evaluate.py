"""Evaluation script across paper attacks and real-world codec/desync attacks."""

import argparse
import csv
import os
import time
import torch
from torch.utils.data import DataLoader

from src.attacks import AttackPipeline, RealWorldAttacks
from src.dataset import SpeechSegmentDataset
from src.metrics import compute_ber, compute_pesq, compute_snr
from src.models import count_parameters
from src.stft_utils import stft_forward, stft_inverse
from train import build_models


PAPER_MODES = ["none", "rn", "lf", "ss", "rn+lf+ss"]
REALWORLD_MODES = [
    "mp3_64k", "mp3_32k", "aac_64k", "aac_32k",
    "opus_24k", "opus_16k", "resample_8k", "shift_64", "shift_256",
]


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    data_dir: str,
    output_csv: str,
    max_segments: int = 200,
    batch_size: int = 16,
    include_realworld: bool = True,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    variant = ckpt["variant"]
    wm_len = ckpt.get("wm_len", 128)

    embedder, detector, wm_len = build_models(variant, device, wm_len=wm_len)
    embedder.load_state_dict(ckpt["embedder"])
    detector.load_state_dict(ckpt["detector"])
    embedder.eval()
    detector.eval()

    dataset = SpeechSegmentDataset(
        data_dir=data_dir, watermark_len=wm_len, max_segments=max_segments, seed=123
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    attack_pipe = AttackPipeline().to(device)

    snr_list, pesq_list = [], []
    emb_times, det_times = [], []
    ber_by_mode: dict[str, list[float]] = {m: [] for m in PAPER_MODES}
    if include_realworld:
        for m in REALWORLD_MODES:
            ber_by_mode[m] = []

    for wav, wm in loader:
        wav = wav.to(device)
        wm = wm.to(device)

        t0 = time.monotonic()
        if variant == "B":
            wm_wav = embedder(wav, wm)
        else:
            stft_in, rem = stft_forward(wav)
            stft_wm = embedder(stft_in, wm)
            wm_wav = stft_inverse(stft_wm, rem, length=wav.shape[-1])
        emb_times.append((time.monotonic() - t0) * 1000.0 / wav.shape[0])

        snr_list.append(compute_snr(wav, wm_wav))
        p = compute_pesq(wav, wm_wav)
        if p is not None:
            pesq_list.append(p)

        for mode in PAPER_MODES:
            att = attack_pipe(wm_wav, mode=mode)
            td = time.monotonic()
            logits = detector(att) if variant == "B" else detector(stft_forward(att)[0])
            det_times.append((time.monotonic() - td) * 1000.0 / wav.shape[0])
            ber_by_mode[mode].append(compute_ber(logits, wm))

        if include_realworld:
            for mode in REALWORLD_MODES:
                att = RealWorldAttacks.apply(wm_wav, mode)
                logits = detector(att) if variant == "B" else detector(stft_forward(att)[0])
                ber_by_mode[mode].append(compute_ber(logits, wm))

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    mean_snr = sum(snr_list) / len(snr_list)
    mean_pesq = sum(pesq_list) / len(pesq_list) if pesq_list else float("nan")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant", "embedder_params", "detector_params",
            "snr_db", "pesq", "emb_ms_per_2s", "det_ms_per_2s",
            "attack_mode", "ber_pct",
        ])
        for mode, vals in ber_by_mode.items():
            ber_pct = 100.0 * sum(vals) / len(vals)
            writer.writerow([
                variant, count_parameters(embedder), count_parameters(detector),
                round(mean_snr, 3), round(mean_pesq, 3) if pesq_list else "N/A",
                round(sum(emb_times) / len(emb_times), 3),
                round(sum(det_times) / len(det_times), 3),
                mode, round(ber_pct, 4),
            ])
            print(f"[{variant}] {mode:12s} | BER = {ber_pct:6.2f}% | SNR = {mean_snr:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate A077 Watermarking Checkpoint")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_csv", default="eval_results.csv")
    parser.add_argument("--max_segments", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_realworld", action="store_true")
    args = parser.parse_args()

    evaluate_checkpoint(
        ckpt_path=args.ckpt,
        data_dir=args.data_dir,
        output_csv=args.output_csv,
        max_segments=args.max_segments,
        batch_size=args.batch_size,
        include_realworld=not args.no_realworld,
    )


if __name__ == "__main__":
    main()
