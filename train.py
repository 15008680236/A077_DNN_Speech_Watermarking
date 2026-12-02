"""Joint training script for A077 Model A-V1, Model A-V2, Model B, and improved Model A-Plus."""

import argparse
import csv
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from src.attacks import AttackPipeline, DifferentiableRealWorldProxyAttack
from src.dataset import SpeechSegmentDataset
from src.metrics import compute_ber, compute_pesq, compute_snr
from src.models import ModelADetector, ModelAEmbedder, ModelBDetector, ModelBEmbedder
from src.stft_utils import stft_forward, stft_inverse


SCHEDULE_CONFIGS = {
    "A-V1": {
        "gamma_we": 1.0,
        "final_we": None,
        "delta_we": 0.2,
        "gamma_wd": 2.0,
        "final_wd": None,
        "delta_wd": 0.1,
        "K": 10,
        "M": 10,
    },
    "A-V2": {
        "gamma_we": 1.0,
        "final_we": 3.5,
        "delta_we": 0.2,
        "gamma_wd": 2.0,
        "final_wd": 0.5,
        "delta_wd": 0.1,
        "K": 8,
        "M": 10,
    },
    "B": {
        "gamma_we": 1.0,
        "final_we": None,
        "delta_we": 0.2,
        "gamma_wd": 2.0,
        "final_wd": None,
        "delta_wd": 0.1,
        "K": 10,
        "M": 10,
    },
    "A-Plus": {
        "gamma_we": 1.0,
        "final_we": 3.5,
        "delta_we": 0.2,
        "gamma_wd": 2.0,
        "final_wd": 0.5,
        "delta_wd": 0.1,
        "K": 8,
        "M": 10,
    },
}


def get_epoch_weights(
    variant: str,
    epoch_1based: int,
    total_epochs: int,
    prev_val_ber_clean: float,
) -> tuple[float, float, str]:
    """Stage-1 Detector Alignment + smooth Paper Table 3 ramp with clean-BER damping."""
    if variant == "B":
        if epoch_1based == 1:
            return 0.0, 2.00, "none"
        if epoch_1based == 2:
            return 0.0, 2.00, "train"
    else:
        if epoch_1based <= 2:
            return 0.0, 2.00, "train"

    if epoch_1based == 3:
        return 0.25, 2.00, "train"

    p = (epoch_1based - 4) / max(1, total_epochs - 4)
    if variant in ("A-V1", "B"):
        we_target = 0.40 + p * (3.00 - 0.40)
        wd = 2.00 - p * (2.00 - 1.10)
    elif p <= 0.70:
        q = p / 0.70
        we_target = 0.40 + q * (3.20 - 0.40)
        wd = 2.00 - q * (2.00 - 1.30)
    else:
        we_target, wd = 4.50, 0.50

    # Smooth damping only if clean BER exceeds 3%, avoiding bang-bang oscillations
    excess = max(0.0, prev_val_ber_clean - 0.03)
    damp = max(0.25, 1.0 - 15.0 * excess)
    return we_target * damp, wd, "train"


def silence_weighted_stft_loss(stft_in: torch.Tensor, stft_wm: torch.Tensor) -> torch.Tensor:
    """Penalize watermark perturbation more strongly in low-energy/silent STFT regions (psychoacoustic masking)."""
    mag = torch.sqrt(stft_in[:, 0] ** 2 + stft_in[:, 1] ** 2 + 1e-8)
    norm_mag = mag / mag.amax(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    quiet_weight = (1.0 / (0.15 + norm_mag)).unsqueeze(1)
    return torch.mean(quiet_weight * torch.abs(stft_wm - stft_in))


def multi_res_stft_loss(orig_wav: torch.Tensor, wm_wav: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT magnitude L1 loss for perceptual preservation in Model A-Plus."""
    x = orig_wav.squeeze(1)
    y = wm_wav.squeeze(1)
    loss = torch.tensor(0.0, device=orig_wav.device, dtype=orig_wav.dtype)
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256)):
        win = torch.hann_window(n_fft, periodic=True, device=orig_wav.device, dtype=orig_wav.dtype)
        sx = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sy = torch.stft(y, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        loss = loss + F.l1_loss(sy, sx)
    return loss / 3.0


def build_models(variant: str, device: torch.device, wm_len: int = 128) -> tuple[nn.Module, nn.Module, int]:
    if variant == "B":
        emb = ModelBEmbedder(watermark_len=wm_len).to(device)
        det = ModelBDetector(watermark_len=wm_len).to(device)
    else:
        emb = ModelAEmbedder(watermark_len=wm_len).to(device)
        det = ModelADetector(watermark_len=wm_len).to(device)
    return emb, det, wm_len


def forward_joint(
    variant: str,
    embedder: nn.Module,
    detector: nn.Module,
    wav: torch.Tensor,
    wm: torch.Tensor,
    attack_pipe: AttackPipeline,
    proxy_attack: DifferentiableRealWorldProxyAttack | None = None,
    attack_mode: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Embedder -> Time-Domain Attacks -> Detector, returning (wm_wav, logits, emb_loss, det_loss)."""
    if variant == "B":
        wm_wav = embedder(wav, wm)
        emb_loss = 3.0 * F.l1_loss(wm_wav, wav)
        attacked_wav = attack_pipe(wm_wav, mode=attack_mode)
        logits = detector(attacked_wav)
    else:
        stft_in, remainder = stft_forward(wav)
        stft_wm = embedder(stft_in, wm)
        wm_wav = stft_inverse(stft_wm, remainder, length=wav.shape[-1])
        emb_loss = F.l1_loss(stft_wm, stft_in)
        if variant == "A-Plus":
            emb_loss = (
                emb_loss
                + 0.15 * silence_weighted_stft_loss(stft_in, stft_wm)
                + 0.25 * multi_res_stft_loss(wav, wm_wav)
            )
        attacked_wav = attack_pipe(wm_wav, mode=attack_mode)
        if proxy_attack is not None and attack_mode == "train":
            attacked_wav = proxy_attack(attacked_wav, p=0.5)
        stft_att, _ = stft_forward(attacked_wav)
        logits = detector(stft_att)

    det_loss = F.binary_cross_entropy_with_logits(logits, wm)
    return wm_wav, logits, emb_loss, det_loss


@torch.no_grad()
def validate(
    variant: str,
    embedder: nn.Module,
    detector: nn.Module,
    val_loader: DataLoader,
    attack_pipe: AttackPipeline,
    device: torch.device,
) -> dict[str, float]:
    embedder.eval()
    detector.eval()
    snr_vals, ber_clean_vals, ber_att_vals, pesq_vals = [], [], [], []
    pesq_budget = 32
    for wav, wm in val_loader:
        wav = wav.to(device)
        wm = wm.to(device)
        wm_wav, logits_clean, _, _ = forward_joint(
            variant, embedder, detector, wav, wm, attack_pipe, proxy_attack=None, attack_mode="none"
        )
        _, logits_att, _, _ = forward_joint(
            variant, embedder, detector, wav, wm, attack_pipe, proxy_attack=None, attack_mode="rn+lf+ss"
        )
        snr_vals.append(compute_snr(wav, wm_wav))
        ber_clean_vals.append(compute_ber(logits_clean, wm))
        ber_att_vals.append(compute_ber(logits_att, wm))
        if pesq_budget > 0:
            take = min(pesq_budget, wav.shape[0])
            p = compute_pesq(wav[:take], wm_wav[:take])
            if p is not None:
                pesq_vals.append(p)
            pesq_budget -= take
    return {
        "val_snr_db": sum(snr_vals) / max(1, len(snr_vals)),
        "val_ber_clean": sum(ber_clean_vals) / max(1, len(ber_clean_vals)),
        "val_ber_rn_lf_ss": sum(ber_att_vals) / max(1, len(ber_att_vals)),
        "val_pesq": sum(pesq_vals) / len(pesq_vals) if pesq_vals else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train A077 DNN Speech Watermarking")
    parser.add_argument("--variant", choices=list(SCHEDULE_CONFIGS.keys()), default="A-V2")
    parser.add_argument("--data_dir", required=True, help="Directory with wav/flac speech files")
    parser.add_argument("--output_dir", default="runs/default")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--attack_prob", type=float, default=0.45)
    parser.add_argument("--wm_len", type=int, default=128)
    parser.add_argument("--max_segments", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    embedder, detector, wm_len = build_models(args.variant, device, wm_len=args.wm_len)
    dataset = SpeechSegmentDataset(
        data_dir=args.data_dir,
        watermark_len=wm_len,
        max_segments=args.max_segments,
        seed=args.seed,
    )
    val_len = max(1, int(0.1 * len(dataset)))
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(args.seed)
    )

    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_pin,
        drop_last=False,
    )

    attack_pipe = AttackPipeline(
        p_rn=args.attack_prob, p_lf=args.attack_prob, p_ss=args.attack_prob
    ).to(device)
    proxy_attack = DifferentiableRealWorldProxyAttack().to(device) if args.variant == "A-Plus" else None

    all_params = list(embedder.parameters()) + list(detector.parameters())
    optimizer = torch.optim.Adam(all_params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    log_path = os.path.join(args.output_dir, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "w_e", "w_d", "train_emb_loss", "train_det_loss",
            "train_snr_db", "train_ber", "val_snr_db", "val_ber_clean",
            "val_ber_rn_lf_ss", "val_pesq", "epoch_sec",
        ])

        prev_val_ber_clean = 1.0
        has_good_ckpt = False
        best_score = -1e9
        best_fallback_ber = 1e9
        for epoch in range(1, args.epochs + 1):
            t0 = time.monotonic()
            we, wd, epoch_attack_mode = get_epoch_weights(
                args.variant, epoch, args.epochs, prev_val_ber_clean
            )
            if args.variant != "B":
                freeze_emb = epoch <= 1
                for p_param in embedder.parameters():
                    p_param.requires_grad = not freeze_emb
                embedder.train(not freeze_emb)
            else:
                embedder.train()
            detector.train()

            sum_emb, sum_det, sum_snr, sum_ber, steps = 0.0, 0.0, 0.0, 0.0, 0
            for wav, wm in train_loader:
                wav = wav.to(device)
                wm = wm.to(device)
                optimizer.zero_grad()
                wm_wav, logits, emb_loss, det_loss = forward_joint(
                    args.variant, embedder, detector, wav, wm, attack_pipe, proxy_attack, attack_mode=epoch_attack_mode
                )
                total_loss = we * emb_loss + wd * det_loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
                optimizer.step()

                sum_emb += float(emb_loss.item())
                sum_det += float(det_loss.item())
                sum_snr += compute_snr(wav, wm_wav)
                sum_ber += compute_ber(logits, wm)
                steps += 1

            scheduler.step()

            val_stats = validate(args.variant, embedder, detector, val_loader, attack_pipe, device)
            prev_val_ber_clean = val_stats["val_ber_clean"]
            elapsed = time.monotonic() - t0
            row = [
                epoch, we, wd,
                sum_emb / steps, sum_det / steps, sum_snr / steps, sum_ber / steps,
                val_stats["val_snr_db"], val_stats["val_ber_clean"],
                val_stats["val_ber_rn_lf_ss"], val_stats["val_pesq"], round(elapsed, 2),
            ]
            writer.writerow(row)
            f.flush()
            print(
                f"[{args.variant}] Epoch {epoch:02d}/{args.epochs} "
                f"w_e={we:.2f} w_d={wd:.2f} ({epoch_attack_mode}) | "
                f"val_SNR={val_stats['val_snr_db']:.2f} dB "
                f"BER_clean={val_stats['val_ber_clean']*100:.2f}% "
                f"BER_comb={val_stats['val_ber_rn_lf_ss']*100:.2f}% "
                f"({elapsed:.1f}s)"
            )

            ckpt = {
                "variant": args.variant,
                "wm_len": wm_len,
                "epoch": epoch,
                "embedder": embedder.state_dict(),
                "detector": detector.state_dict(),
                "val_stats": val_stats,
            }
            torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
            best_path = os.path.join(args.output_dir, "best.pt")
            if epoch >= 5:
                val_ber = val_stats["val_ber_rn_lf_ss"]
                if val_ber < 0.08:
                    score = val_stats["val_snr_db"] - 250.0 * val_ber
                    if not has_good_ckpt or score > best_score:
                        has_good_ckpt = True
                        best_score = score
                        torch.save(ckpt, best_path)
                elif not has_good_ckpt and val_ber < best_fallback_ber:
                    best_fallback_ber = val_ber
                    torch.save(ckpt, best_path)
            elif epoch == 1:
                torch.save(ckpt, best_path)


if __name__ == "__main__":
    main()
