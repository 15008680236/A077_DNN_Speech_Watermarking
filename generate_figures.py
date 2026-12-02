"""Generate publication-grade figures from real training logs, eval CSVs, and demo audio."""

import csv
import json
import os
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "A-V1": "#006938",    # Deep forest green
    "A-V2": "#264653",    # Slate teal
    "B": "#6C757D",       # Neutral slate
    "A-Plus": "#A64100",  # Accent rust orange
}

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RES, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _read_train_log(variant: str) -> list[dict[str, float]]:
    path = os.path.join(RES, variant, "train_log.csv")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def _read_eval_csv(variant: str) -> dict[str, dict[str, float]]:
    path = os.path.join(RES, f"eval_{variant}.csv")
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["attack_mode"]] = {
                "snr_db": float(r["snr_db"]),
                "pesq": float(r["pesq"]),
                "ber_pct": float(r["ber_pct"]),
                "emb_ms": float(r["emb_ms_per_2s"]),
                "det_ms": float(r["det_ms_per_2s"]),
            }
    return out


def plot_fig1_training_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    variants = ["A-V1", "A-V2", "B", "A-Plus"]
    labels = {
        "A-V1": "Model A-V1 (STFT 复现基线)",
        "A-V2": "Model A-V2 (高保真权重调度)",
        "B": "Model B (时域 1D U-Net)",
        "A-Plus": "Model A-Plus (改进抗去同步/编解码)",
    }

    for var in variants:
        rows = _read_train_log(var)
        ep = [r["epoch"] for r in rows]
        snr = [r["val_snr_db"] for r in rows]
        ber_c = [100.0 * r["val_ber_clean"] for r in rows]
        ber_a = [100.0 * r["val_ber_rn_lf_ss"] for r in rows]
        lw = 2.6 if var in ("A-V1", "A-Plus") else 1.8
        axes[0].plot(ep, snr, label=labels[var], color=COLORS[var], linewidth=lw, marker="o", markersize=3)
        axes[1].plot(ep, ber_c, label=f"{var} (无攻击)", color=COLORS[var], linewidth=lw, linestyle="-")
        axes[1].plot(ep, ber_a, label=f"{var} (RN+LF+SS)", color=COLORS[var], linewidth=1.6, linestyle="--", alpha=0.8)

    axes[0].axvline(2.5, color="#888888", linestyle=":", linewidth=1.1)
    axes[0].text(2.8, 32.0, "Stage 1->2\n联合动态调度", fontsize=8.5, color="#555555")
    axes[0].set_title("验证集语音保真度 (SNR) 演化曲线", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
    axes[0].set_ylabel("SNR (dB)", fontsize=10.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("验证集误码率 (BER %) 演化曲线", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
    axes[1].set_ylabel("BER (%)", fontsize=10.5)
    axes[1].set_ylim(-1, 25)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.6, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_training_curves.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig2_paper_attacks() -> None:
    modes = ["none", "rn", "lf", "ss", "rn+lf+ss"]
    mode_names = ["Clean\n(无攻击)", "RN\n(30dB 噪声)", "LF\n(4kHz 低通)", "SS\n(1000点抑制)", "RN+LF+SS\n(三合一组合)"]
    variants = ["A-V1", "A-V2", "B", "A-Plus"]
    evals = {v: _read_eval_csv(v) for v in variants}

    x = np.arange(len(modes))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11.0, 4.8), dpi=300)
    for i, var in enumerate(variants):
        vals = [evals[var][m]["ber_pct"] for m in modes]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=f"{var} (SNR={evals[var]['none']['snr_db']:.1f} dB)", color=COLORS[var])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(mode_names, fontsize=10)
    ax.set_ylabel("误码率 BER (%)", fontsize=11)
    ax.set_title("论文基准攻击测试对比 (AISHELL-1 未见说话人测试集, 200 段)", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0, max(7.8, ax.get_ylim()[1] + 0.8))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_paper_attacks_ber.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig3_realworld_and_recovery() -> None:
    codecs = ["mp3_64k", "mp3_32k", "aac_64k", "aac_32k", "opus_24k", "opus_16k", "resample_8k"]
    codec_names = ["MP3\n64k", "MP3\n32k", "AAC\n64k", "AAC\n32k", "Opus\n24k", "Opus\n16k", "Resample\n8kHz"]
    desyncs = ["shift_64", "shift_256"]
    desync_names = ["时间去同步\nShift +64 (4ms)", "半帧反相去同步\nShift +256 (16ms)"]

    variants = ["A-V1", "A-V2", "B", "A-Plus"]
    evals = {v: _read_eval_csv(v) for v in variants}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    x1 = np.arange(len(codecs))
    w = 0.19
    for i, var in enumerate(variants):
        vals = [evals[var][m]["ber_pct"] for m in codecs]
        ax1.bar(x1 + (i - 1.5) * w, vals, width=w, label=var, color=COLORS[var])
    ax1.set_xticks(x1)
    ax1.set_xticklabels(codec_names, fontsize=9.5)
    ax1.set_ylabel("误码率 BER (%)", fontsize=10.5)
    ax1.set_title("(a) 真实社交编解码与 8kHz 重采样攻击 BER", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, 8.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper left")

    x2 = np.arange(len(desyncs))
    for i, var in enumerate(variants):
        vals = [evals[var][m]["ber_pct"] for m in desyncs]
        bars = ax2.bar(x2 + (i - 1.5) * w, vals, width=w, label=var, color=COLORS[var])
        for bar, val in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if var == "A-Plus" else "normal")

    ax2.axhline(50.0, color="#888888", linestyle=":", linewidth=1.2)
    ax2.text(0.42, 52.0, "50% 随机猜测线", fontsize=8.5, color="#666666")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(desync_names, fontsize=9.5)
    ax2.set_ylabel("误码率 BER (%)", fontsize=10.5)
    ax2.set_title("(b) 真实去同步失效 vs A-Plus 修复效果", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_realworld_and_recovery.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig4_waveform_spectrogram() -> None:
    clip0 = os.path.join(RES, "demo_samples", "clip0")
    sr, orig = wavfile.read(os.path.join(clip0, "orig.wav"))
    _, wm_av2 = wavfile.read(os.path.join(clip0, "wm_AV2.wav"))
    _, wm_ap = wavfile.read(os.path.join(clip0, "wm_APlus.wav"))

    orig = orig.astype(np.float32) / 32768.0
    wm_av2 = wm_av2.astype(np.float32) / 32768.0
    wm_ap = wm_ap.astype(np.float32) / 32768.0
    t = np.arange(len(orig)) / sr

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.2), dpi=300)

    # Top-left: full waveform + 10x residual (A-V2)
    axes[0, 0].plot(t, orig, color="#264653", alpha=0.85, linewidth=0.7, label="原始语音 x(t)")
    axes[0, 0].plot(t, 5.0 * (wm_av2 - orig), color="#006938", alpha=0.75, linewidth=0.7, label="5x 水印残差 (A-V2)")
    axes[0, 0].set_title("原始语音与 5x 放大时域水印残差 (Clip 0)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("时间 (s)")
    axes[0, 0].set_ylabel("归一化幅值")
    axes[0, 0].legend(fontsize=8.5, loc="upper right")
    axes[0, 0].grid(True, linestyle="--", alpha=0.3)

    # Top-right: zoomed 30ms window comparing orig vs A-V2 vs A-Plus
    s0, s1 = int(0.55 * sr), int(0.58 * sr)
    axes[0, 1].plot(t[s0:s1] * 1000, orig[s0:s1], color="#17221B", linewidth=1.6, label="原始信号")
    axes[0, 1].plot(t[s0:s1] * 1000, wm_av2[s0:s1], color="#006938", linestyle="--", linewidth=1.2, label="Model A-V2 (29.7 dB)")
    axes[0, 1].plot(t[s0:s1] * 1000, wm_ap[s0:s1], color="#A64100", linestyle=":", linewidth=1.4, label="Model A-Plus (28.0 dB)")
    axes[0, 1].set_title("局部 30 ms 波形贴合对比 (人耳几乎不可分辨)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("时间 (ms)")
    axes[0, 1].set_ylabel("归一化幅值")
    axes[0, 1].legend(fontsize=8.5, loc="upper right")
    axes[0, 1].grid(True, linestyle="--", alpha=0.3)

    # Bottom-left & Bottom-right: STFT magnitude of watermark residual (A-V2 vs A-Plus)
    for ax, diff, title in [
        (axes[1, 0], wm_av2 - orig, "Model A-V2 水印残差 STFT 语谱图"),
        (axes[1, 1], wm_ap - orig, "Model A-Plus 水印残差 STFT 语谱图"),
    ]:
        Pxx, freqs, bins, im = ax.specgram(diff, NFFT=1024, Fs=sr, noverlap=512, cmap="magma", vmin=-95, vmax=-30)
        ax.axhline(4000, color="#00FFAA", linestyle="--", linewidth=1.1, label="4 kHz LPF 截止线")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("频率 (Hz)")
        ax.legend(fontsize=8.5, loc="upper right")
        fig.colorbar(im, ax=ax, label="能量 (dB)")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_waveform_spectrogram_residual.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig5_mechanism_band_energy() -> None:
    with open(os.path.join(RES, "band_energy.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    variants = ["A-V1", "A-V2", "B", "A-Plus"]
    bands = ["0-1kHz", "1-3.4kHz", "3.4-4kHz", "4-8kHz"]
    band_colors = ["#006938", "#2A9D8F", "#E9C46A", "#A64100"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    bottom = np.zeros(len(variants))
    x = np.arange(len(variants))
    for b, c in zip(bands, band_colors):
        vals = np.array([data[v][b] for v in variants])
        bars = ax1.bar(x, vals, bottom=bottom, width=0.52, label=b, color=c)
        for idx, val in enumerate(vals):
            if val >= 8.0:
                ax1.text(x[idx], bottom[idx] + val / 2, f"{val:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, fontsize=10.5)
    ax1.set_ylabel("水印能量占比 (%)", fontsize=10.5)
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) 各频段水印能量分布 (0-4 kHz 通带集中度达 99%)", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper center", ncol=4, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    active = [data[v]["active_speech_energy_pct"] for v in variants]
    silence = [data[v]["silence_energy_pct"] for v in variants]
    w = 0.34
    ax2.bar(x - w / 2, active, width=w, color="#006938", label="活跃语音段能量 (%)")
    ax2.bar(x + w / 2, silence, width=w, color="#A64100", label="静音/弱音段能量 (%)")
    for i in range(len(variants)):
        ax2.text(x[i] - w / 2, active[i] + 1.5, f"{active[i]:.1f}%", ha="center", fontsize=8.5)
        ax2.text(x[i] + w / 2, silence[i] + 1.5, f"{silence[i]:.1f}%", ha="center", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(variants, fontsize=10.5)
    ax2.set_ylabel("能量占比 (%)", fontsize=10.5)
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 语音活跃段 vs 静音段水印自适应分布", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_mechanism_band_energy.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_training_curves()
    plot_fig2_paper_attacks()
    plot_fig3_realworld_and_recovery()
    plot_fig4_waveform_spectrogram()
    plot_fig5_mechanism_band_energy()
    print("Generated all 5 figures in:", FIG_DIR)
