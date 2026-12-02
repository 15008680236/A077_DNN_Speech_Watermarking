"""Interactive Web Frontend & Inference Server for A077 DNN Speech Watermarking."""

import base64
from contextlib import asynccontextmanager
import io
import os
import uuid
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as sp_signal
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from src.attacks import AttackPipeline, RealWorldAttacks
from src.metrics import compute_ber, compute_snr
from src.stft_utils import stft_forward, stft_inverse
from train import build_models

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RESULTS_DIR = os.path.join(ROOT, "results")
DEMO_DIR = os.path.join(RESULTS_DIR, "demo_samples")
DEVICE = torch.device("cpu")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_models()
    yield


app = FastAPI(title="A077 DNN 语音数字水印与抗去同步验证平台", lifespan=lifespan)

MODELS: dict[str, tuple[torch.nn.Module, torch.nn.Module, int]] = {}
SESSIONS: dict[str, dict] = {}
ATTACK_PIPE = AttackPipeline().to(DEVICE)


class EmbedRequest(BaseModel):
    sample_id: str = "clip2"
    variant: str = "A-Plus"
    message: str = "BIT-A077-WaterMk"
    wav_b64: str | None = None


class AttackDetectRequest(BaseModel):
    session_id: str
    attack_mode: str = "none"


class CompareRequest(BaseModel):
    sample_id: str = "clip2"
    message: str = "BIT-A077-WaterMk"


def _load_models() -> None:
    for var in ["A-V1", "A-V2", "B", "A-Plus"]:
        candidates = [
            os.path.join(CKPT_DIR, var, "best.pt"),
            os.path.join(RESULTS_DIR, var, "best.pt"),
        ]
        ckpt_path = next((p for p in candidates if os.path.exists(p)), None)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            wm_len = ckpt.get("wm_len", 128)
            emb, det, _ = build_models(var, DEVICE, wm_len=wm_len)
            emb.load_state_dict(ckpt["embedder"])
            det.load_state_dict(ckpt["detector"])
            emb.eval()
            det.eval()
            MODELS[var] = (emb, det, wm_len)


def text_to_bits(text: str, n_bits: int = 128) -> np.ndarray:
    """Encode arbitrary text or 0/1 bitstring into fixed n_bits array."""
    clean = text.strip()
    if clean and set(clean) <= {"0", "1"} and len(clean) >= 8:
        arr = [int(c) for c in clean[:n_bits]]
        while len(arr) < n_bits:
            arr.append(0)
        return np.array(arr, dtype=np.float32)
    raw = clean.encode("utf-8")[: n_bits // 8]
    raw = raw.ljust(n_bits // 8, b"\x00")
    bits = []
    for byte in raw:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return np.array(bits[:n_bits], dtype=np.float32)


def bits_to_text(bits: np.ndarray) -> str:
    chars = []
    for i in range(0, len(bits) - 7, 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | int(b)
        if val == 0:
            continue
        chars.append(val)
    try:
        return bytes(chars).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _wav_bytes_b64(wav_tensor: torch.Tensor, sr: int = 16000) -> str:
    arr = np.clip(wav_tensor.detach().cpu().squeeze().numpy(), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _load_wav_upload_or_sample(sample_id: str, file_bytes: bytes | None) -> torch.Tensor:
    if file_bytes:
        sr, data = wavfile.read(io.BytesIO(file_bytes))
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        else:
            audio = data.astype(np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            gcd = np.gcd(sr, 16000)
            audio = sp_signal.resample_poly(audio, 16000 // gcd, sr // gcd).astype(np.float32)
    else:
        path = os.path.join(DEMO_DIR, sample_id, "orig.wav")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
        sr, data = wavfile.read(path)
        audio = data.astype(np.float32) / 32768.0

    if len(audio) >= 32768:
        audio = audio[:32768]
    else:
        audio = np.pad(audio, (0, 32768 - len(audio)))
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = (audio / peak) * 0.85
    return torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)


def _render_embed_plot(orig: np.ndarray, wm: np.ndarray, variant: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.1), dpi=140, facecolor="#FFFFFF")
    t = np.arange(len(orig)) / 16000.0
    res_color = "#C2410C" if variant == "A-Plus" else "#006938"

    axes[0].plot(t, orig, color="#1E3A4C", linewidth=0.70, alpha=0.82, label="原始语音 x(t)")
    axes[0].plot(t, 5.0 * (wm - orig), color=res_color, linewidth=0.70, alpha=0.88, label="5× 水印残差")
    axes[0].set_title(f"{variant} 时域波形与 5× 放大水印残差", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    axes[0].set_xlabel("时间 (s)", fontsize=9, color="#475569")
    axes[0].set_ylabel("归一化幅值", fontsize=9, color="#475569")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].spines["left"].set_color("#CBD5E1")
    axes[0].spines["bottom"].set_color("#CBD5E1")
    axes[0].legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    axes[0].grid(True, linestyle="--", alpha=0.25, color="#94A3B8")

    axes[1].specgram(wm - orig, NFFT=1024, Fs=16000, noverlap=512, cmap="magma", vmin=-95, vmax=-30)
    axes[1].axhline(4000, color="#34D399", linestyle="--", linewidth=1.2)
    axes[1].text(0.05, 4280, "4 kHz 语音频带边界", color="#6EE7B7", fontsize=8.2, fontweight="bold")
    axes[1].set_title("水印残差 STFT 时频能量分布", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    axes[1].set_xlabel("时间 (s)", fontsize=9, color="#475569")
    axes[1].set_ylabel("频率 (Hz)", fontsize=9, color="#475569")

    fig.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def _embed(variant: str, wav: torch.Tensor, wm_t: torch.Tensor) -> torch.Tensor:
    emb, _, _ = MODELS[variant]
    if variant == "B":
        return emb(wav, wm_t)
    stft_in, rem = stft_forward(wav)
    return stft_inverse(emb(stft_in, wm_t), rem, length=wav.shape[-1])


@torch.no_grad()
def _detect(variant: str, wav: torch.Tensor) -> np.ndarray:
    _, det, _ = MODELS[variant]
    logits = det(wav) if variant == "B" else det(stft_forward(wav)[0])
    return (torch.sigmoid(logits).squeeze(0).cpu().numpy() >= 0.5).astype(int)


def _apply_attack(wav: torch.Tensor, attack_mode: str) -> torch.Tensor:
    if attack_mode in ("none", "rn", "lf", "ss", "rn+lf+ss"):
        return ATTACK_PIPE(wav, mode=attack_mode)
    return RealWorldAttacks.apply(wav, attack_mode)


@app.get("/api/samples")
def list_samples():
    samples = []
    if os.path.isdir(DEMO_DIR):
        for name in sorted(os.listdir(DEMO_DIR)):
            if os.path.isdir(os.path.join(DEMO_DIR, name)):
                samples.append(name)
    return {"samples": samples, "models": list(MODELS.keys())}


@app.post("/api/embed")
async def api_embed(req: EmbedRequest):
    if req.variant not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"未加载模型 {req.variant}，请将权重放入 checkpoints/{req.variant}/best.pt 后重启 app.py",
        )
    file_bytes = base64.b64decode(req.wav_b64.split(",")[-1]) if req.wav_b64 else None
    wav = _load_wav_upload_or_sample(req.sample_id, file_bytes)

    wm_len = MODELS[req.variant][2]
    if req.message.strip().upper() == "RANDOM":
        bits_np = np.random.randint(0, 2, size=wm_len).astype(np.float32)
    else:
        bits_np = text_to_bits(req.message, wm_len)
    wm_t = torch.from_numpy(bits_np).unsqueeze(0)

    wm_wav = _embed(req.variant, wav, wm_t)
    snr_db = round(compute_snr(wav, wm_wav), 2)
    orig_b64 = _wav_bytes_b64(wav)
    wm_b64 = _wav_bytes_b64(wm_wav)
    plot_b64 = _render_embed_plot(wav.squeeze().numpy(), wm_wav.squeeze().numpy(), req.variant)

    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {
        "variant": req.variant,
        "orig_wav": wav,
        "wm_wav": wm_wav,
        "bits": bits_np.astype(int).tolist(),
        "message": req.message,
    }
    return {
        "session_id": sid,
        "variant": req.variant,
        "snr_db": snr_db,
        "bits_str": "".join(str(b) for b in bits_np.astype(int).tolist()),
        "orig_audio": orig_b64,
        "wm_audio": wm_b64,
        "plot": plot_b64,
    }


@app.post("/api/attack_detect")
async def api_attack_detect(req: AttackDetectRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session expired; please click Embed first")
    sess = SESSIONS[req.session_id]
    variant = sess["variant"]
    wm_wav = sess["wm_wav"]
    gt_bits = np.array(sess["bits"], dtype=int)

    att_wav = _apply_attack(wm_wav, req.attack_mode)
    pred_bits = _detect(variant, att_wav)
    errors = (pred_bits != gt_bits).astype(int)
    ber_pct = round(100.0 * float(errors.mean()), 2)
    acc_pct = round(100.0 - ber_pct, 2)

    return {
        "attack_mode": req.attack_mode,
        "ber_pct": ber_pct,
        "acc_pct": acc_pct,
        "bit_errors": int(errors.sum()),
        "total_bits": len(gt_bits),
        "pred_bits_str": "".join(str(int(b)) for b in pred_bits.tolist()),
        "gt_bits_str": "".join(str(int(b)) for b in gt_bits.tolist()),
        "decoded_text": bits_to_text(pred_bits),
        "att_audio": _wav_bytes_b64(att_wav),
    }


@app.post("/api/compare_desync")
async def api_compare_desync(req: CompareRequest):
    wav = _load_wav_upload_or_sample(req.sample_id, None)
    bits_np = text_to_bits(req.message, 128)
    wm_t = torch.from_numpy(bits_np).unsqueeze(0)
    gt = bits_np.astype(int)

    attacks = ["none", "rn+lf+ss", "opus_24k", "shift_64", "shift_256"]
    results = []
    for var in ["A-V2", "A-Plus"]:
        if var not in MODELS:
            continue
        wm_wav = _embed(var, wav, wm_t)
        row = {"variant": var, "snr_db": round(compute_snr(wav, wm_wav), 2), "attacks": {}}
        for att_m in attacks:
            att_w = _apply_attack(wm_wav, att_m)
            pred = _detect(var, att_w)
            ber = round(100.0 * float((pred != gt).mean()), 2)
            row["attacks"][att_m] = {"ber_pct": ber, "decoded": bits_to_text(pred)}
        results.append(row)
    return {"sample_id": req.sample_id, "message": req.message, "results": results}


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>A077 DNN 语音数字水印与抗去同步验证平台</title>
<style>
  :root {
    --green: #006938;
    --green-dark: #004D29;
    --green-soft: #ECFDF5;
    --teal: #1E3A4C;
    --orange: #B45309;
    --rust: #A64100;
    --rust-soft: #FFF7ED;
    --ink: #0F172A;
    --muted: #475569;
    --bg: #F3F6F4;
    --card: #FFFFFF;
    --border: #DCE5E0;
    --shadow: 0 8px 24px -6px rgba(15, 23, 42, 0.08), 0 2px 6px -1px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
    background: radial-gradient(circle at top right, #E6F2EC 0%, var(--bg) 42%, #EEF2F5 100%);
    color: var(--ink);
    line-height: 1.5;
  }
  header.hero {
    background: linear-gradient(125deg, #004D29 0%, #006938 48%, #1E3A4C 100%);
    color: #fff;
    padding: 18px 34px;
    box-shadow: 0 4px 18px rgba(0, 77, 41, 0.22);
    position: relative;
    overflow: hidden;
  }
  .hero-inner {
    max-width: 1220px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    position: relative;
    z-index: 1;
  }
  .hero-brand { display: flex; align-items: center; gap: 14px; }
  .hero-icon {
    width: 44px; height: 44px; border-radius: 12px;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.24);
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
  }
  .hero h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: 0.2px; }
  .hero .sub { font-size: 12.5px; color: rgba(255,255,255,0.86); margin-top: 2px; }
  .hero-badges { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
  .pill {
    font-size: 11.5px; font-weight: 600; padding: 5px 11px; border-radius: 999px;
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.22);
    color: #ECFDF5; backdrop-filter: blur(4px);
  }

  .container { max-width: 1220px; margin: 20px auto 34px; padding: 0 20px; display: grid; gap: 18px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid #EEF2F0;
  }
  .card-head h2 {
    margin: 0; font-size: 15.5px; font-weight: 700; color: var(--ink);
    display: flex; align-items: center; gap: 8px;
  }
  .step-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 24px; height: 24px; border-radius: 7px; font-size: 12px; font-weight: 700;
    background: var(--green); color: #fff;
  }
  .step-badge.teal { background: var(--teal); }
  .step-badge.rust { background: var(--rust); }
  .step-tag {
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    background: #F1F5F9; color: var(--muted);
  }

  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: end; margin-bottom: 12px; }
  label.field {
    display: flex; flex-direction: column; gap: 5px;
    font-size: 12.5px; font-weight: 600; color: #334155;
  }
  select, input[type="text"], input[type="file"] {
    padding: 8px 11px; border: 1px solid #CBD5E1; border-radius: 8px;
    font-size: 13px; background: #F8FAFC; color: var(--ink);
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  select:focus, input[type="text"]:focus {
    outline: none; border-color: var(--green);
    box-shadow: 0 0 0 3px rgba(0, 105, 56, 0.12); background: #fff;
  }

  /* Quick interactive model selector cards synced with #variant select */
  .model-pills { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
  .model-pill {
    border: 1.5px solid var(--border); border-radius: 10px; padding: 8px 9px;
    background: #F8FAF9; cursor: pointer; transition: all 0.15s ease; text-align: left;
  }
  .model-pill:hover { border-color: #86EFAC; background: #F0FDF4; }
  .model-pill.active {
    border-color: var(--green); background: var(--green-soft);
    box-shadow: 0 2px 8px rgba(0, 105, 56, 0.12);
  }
  .model-pill .mp-name { font-size: 12.5px; font-weight: 700; color: var(--ink); display: block; }
  .model-pill.active .mp-name { color: var(--green-dark); }
  .model-pill .mp-sub { font-size: 10.5px; color: var(--muted); display: block; margin-top: 1px; }

  /* Attack preset chips synced with #attack_mode select */
  .chip-bar { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  .chip {
    font-size: 11.5px; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid #CBD5E1; background: #F8FAFC; color: #334155; cursor: pointer;
    transition: all 0.15s ease;
  }
  .chip:hover { border-color: var(--teal); color: var(--teal); }
  .chip.active { background: var(--teal); border-color: var(--teal); color: #fff; }
  .chip.danger.active { background: var(--rust); border-color: var(--rust); color: #fff; }

  button.btn-primary {
    padding: 9px 18px; border: none; border-radius: 9px; font-size: 13.5px; font-weight: 700;
    cursor: pointer; color: #fff;
    background: linear-gradient(135deg, var(--green) 0%, var(--green-dark) 100%);
    box-shadow: 0 3px 10px rgba(0, 105, 56, 0.24);
    transition: transform 0.12s, box-shadow 0.12s;
  }
  button.btn-primary:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 5px 14px rgba(0, 105, 56, 0.30); }
  button.btn-teal {
    padding: 9px 18px; border: none; border-radius: 9px; font-size: 13.5px; font-weight: 700;
    cursor: pointer; color: #fff;
    background: linear-gradient(135deg, #264653 0%, #1E3A4C 100%);
    box-shadow: 0 3px 10px rgba(30, 58, 76, 0.22);
  }
  button.btn-rust {
    padding: 9px 18px; border: none; border-radius: 9px; font-size: 13.5px; font-weight: 700;
    cursor: pointer; color: #fff;
    background: linear-gradient(135deg, #C2410C 0%, #A64100 100%);
    box-shadow: 0 3px 10px rgba(166, 65, 0, 0.22);
  }
  button:disabled { opacity: 0.5; cursor: not-allowed; }

  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 12px 0; }
  .kpi {
    background: linear-gradient(180deg, #F6FAF7 0%, #EDF5F0 100%);
    border: 1px solid #CBE0D4; border-radius: 10px; padding: 9px 12px;
  }
  .kpi .lbl { font-size: 11px; color: #475569; font-weight: 600; }
  .kpi .val { font-size: 18px; font-weight: 800; color: var(--green); margin-top: 2px; line-height: 1.2; }
  .kpi.warn {
    background: linear-gradient(180deg, #FFF7ED 0%, #FFEDD5 100%);
    border-color: #FDBA74;
  }
  .kpi.warn .val { color: var(--rust); }

  /* Custom interactive audio player widget with live progress bar + equalizer */
  .audio-stack { display: grid; gap: 8px; margin-top: 8px; }
  .audio-widget {
    border: 1px solid var(--border); border-radius: 10px; padding: 9px 12px;
    background: #F8FAF9; transition: all 0.2s ease;
  }
  .audio-widget.playing {
    border-color: var(--green); background: #ECFDF5;
    box-shadow: 0 0 0 3px rgba(0, 105, 56, 0.10);
  }
  .audio-widget.warn.playing {
    border-color: var(--rust); background: #FFF7ED;
    box-shadow: 0 0 0 3px rgba(166, 65, 0, 0.10);
  }
  .aw-top { display: flex; align-items: center; gap: 10px; }
  .play-btn {
    width: 32px; height: 32px; border-radius: 50%; border: none; cursor: pointer;
    background: var(--green); color: #fff; font-size: 12px; font-weight: 700;
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(0, 105, 56, 0.24);
  }
  .audio-widget.warn .play-btn { background: var(--rust); }
  .aw-meta { flex: 1; min-width: 0; }
  .aw-title-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .aw-title { font-size: 12px; font-weight: 700; color: var(--ink); }
  .aw-status { font-size: 11px; font-weight: 600; color: var(--muted); font-variant-numeric: tabular-nums; }
  .audio-widget.playing .aw-status { color: var(--green-dark); }
  .audio-widget.warn.playing .aw-status { color: var(--rust); }
  .aw-track {
    margin-top: 6px; height: 6px; border-radius: 999px;
    background: #DCE5E0; overflow: hidden;
  }
  .aw-fill {
    height: 100%; width: 0%; border-radius: 999px;
    background: linear-gradient(90deg, var(--green), #10B981);
    transition: width 0.05s linear;
  }
  .audio-widget.warn .aw-fill { background: linear-gradient(90deg, var(--rust), #F97316); }
  .eq-bars { display: flex; align-items: flex-end; gap: 2px; height: 18px; width: 28px; }
  .eq-bar {
    flex: 1; border-radius: 2px; background: #94A3B8; height: 4px;
    transition: height 0.12s ease;
  }
  .audio-widget.playing .eq-bar { background: var(--green); animation: eqPulse 0.55s infinite ease-in-out alternate; }
  .audio-widget.warn.playing .eq-bar { background: var(--rust); }
  .eq-bar:nth-child(2) { animation-delay: 0.10s; }
  .eq-bar:nth-child(3) { animation-delay: 0.22s; }
  .eq-bar:nth-child(4) { animation-delay: 0.06s; }
  .eq-bar:nth-child(5) { animation-delay: 0.18s; }
  .eq-bar:nth-child(6) { animation-delay: 0.28s; }
  @keyframes eqPulse {
    0% { height: 4px; }
    100% { height: 17px; }
  }
  audio.native-hidden { display: none; }

  .bitgrid-wrap { margin-top: 10px; }
  .bitgrid-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; color: var(--muted); margin-bottom: 5px; font-weight: 600;
  }
  .bitgrid {
    font-family: "Cascadia Mono", Consolas, monospace; font-size: 11.5px; line-height: 1.75;
    word-break: break-word; background: #F8FAFC; padding: 9px 11px;
    border-radius: 8px; border: 1px solid var(--border);
  }
  .byte-grp { display: inline-block; margin-right: 7px; }
  .bit-ok { color: var(--green); }
  .bit-err {
    background: #FED7AA; color: #9A3412; font-weight: 800;
    border-radius: 3px; padding: 0 1px;
  }

  table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; margin-top: 10px; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  th, td { padding: 9px 11px; text-align: center; border-bottom: 1px solid #E2E8F0; }
  th { background: #1E3A4C; color: #FFFFFF; font-weight: 700; font-size: 12.5px; }
  tr:last-child td { border-bottom: none; }
  tbody tr:nth-child(even) { background: #F8FAF9; }
  .badge-ok {
    display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 12px;
    background: #DCFCE7; color: #166534;
  }
  .badge-bad {
    display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 12px;
    background: #FFEDD5; color: #9A3412;
  }
  img.plot { width: 100%; border-radius: 8px; border: 1px solid #E2E8F0; margin-top: 4px; }
</style>
</head>
<body>
<header class="hero">
  <div class="hero-inner">
    <div class="hero-brand">
      <div class="hero-icon">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round">
          <path d="M3 12v0M7 8v8M11 4v16M15 7v10M19 10v4M22 12v0"/>
        </svg>
      </div>
      <div>
        <h1>A077 DNN 语音数字水印与抗去同步验证平台</h1>
        <div class="sub">基于联合优化自编码嵌入器与检测器 (Pavlović et al., DSP 2022) + Model A-Plus 抗去同步改进</div>
      </div>
    </div>
    <div class="hero-badges">
      <span class="pill">AISHELL-1 未见说话人</span>
      <span class="pill">16 kHz · 128 bit (64 bps)</span>
      <span class="pill" id="hero_models_pill">模型检测中...</span>
    </div>
  </div>
</header>

<div class="container">
  <div id="missing_ckpt_banner" style="display:none; background:#FFFBEB; border:1px solid #F59E0B; color:#92400E; padding:12px 16px; border-radius:10px; font-size:13px; font-weight:600;"></div>
  <div class="grid-2">
    <!-- Left Card: Embedder -->
    <div class="card">
      <div class="card-head">
        <h2><span class="step-badge">1</span> 载体语音与水印嵌入 (Embedder)</h2>
        <span class="step-tag">任意文本 / 自定义 WAV</span>
      </div>

      <div class="model-pills" id="model_pills">
        <div class="model-pill" data-var="A-V1" onclick="pickVariant('A-V1')">
          <span class="mp-name">Model A-V1</span><span class="mp-sub">STFT 复现基线 (30.4dB)</span>
        </div>
        <div class="model-pill" data-var="A-V2" onclick="pickVariant('A-V2')">
          <span class="mp-name">Model A-V2</span><span class="mp-sub">高保真调度 (29.9dB)</span>
        </div>
        <div class="model-pill" data-var="B" onclick="pickVariant('B')">
          <span class="mp-name">Model B</span><span class="mp-sub">时域 1D U-Net (18.5dB)</span>
        </div>
        <div class="model-pill active" data-var="A-Plus" onclick="pickVariant('A-Plus')">
          <span class="mp-name">Model A-Plus ★</span><span class="mp-sub">抗去同步改进 (27.9dB)</span>
        </div>
      </div>

      <div class="row">
        <label class="field">测试语音样本
          <select id="sample_id">
            <option value="clip0">clip0 (未见说话人 #0)</option>
            <option value="clip1">clip1 (未见说话人 #25)</option>
            <option value="clip2" selected>clip2 (未见说话人 #60)</option>
          </select>
        </label>
        <label class="field" style="flex:1;">模型版本
          <select id="variant" onchange="syncVariantUI(this.value)">
            <option value="A-V1">Model A-V1 (STFT 复现基线)</option>
            <option value="A-V2">Model A-V2 (高保真权重调度)</option>
            <option value="B">Model B (时域 1D U-Net)</option>
            <option value="A-Plus" selected>Model A-Plus (抗编解码/去同步改进)</option>
          </select>
        </label>
      </div>

      <div class="row">
        <label class="field" style="flex:1;">嵌入文本或 128-bit 二进制串 (可填 RANDOM)
          <input type="text" id="message" value="BIT-A077-WaterMk" />
        </label>
        <label class="field">上传自定义 WAV
          <input type="file" id="wav_file" accept=".wav" style="width:190px;" />
        </label>
      </div>

      <button id="btn_embed" class="btn-primary" onclick="runEmbed()">嵌入数字水印 (Embed)</button>

      <div class="metrics" id="embed_kpis" style="display:none;">
        <div class="kpi"><div class="lbl">语音保真度 SNR</div><div class="val" id="kpi_snr">-</div></div>
        <div class="kpi"><div class="lbl">水印容量</div><div class="val">128 bit · 64 bps</div></div>
        <div class="kpi"><div class="lbl">当前嵌入模型</div><div class="val" id="kpi_model">-</div></div>
      </div>

      <div id="audio_embed_box" style="display:none;">
        <div class="audio-stack">
          <div class="audio-widget" id="player_orig">
            <audio id="audio_orig" class="native-hidden"></audio>
            <div class="aw-top">
              <button type="button" class="play-btn" id="btn_play_orig" onclick="toggleAudio('orig')">▶</button>
              <div class="aw-meta">
                <div class="aw-title-row">
                  <span class="aw-title">原始语音 (Original · 16 kHz)</span>
                  <span class="aw-status" id="status_orig">就绪 · 2.05s</span>
                </div>
                <div class="aw-track"><div class="aw-fill" id="fill_orig"></div></div>
              </div>
              <div class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></div>
            </div>
          </div>

          <div class="audio-widget" id="player_wm">
            <audio id="audio_wm" class="native-hidden"></audio>
            <div class="aw-top">
              <button type="button" class="play-btn" id="btn_play_wm" onclick="toggleAudio('wm')">▶</button>
              <div class="aw-meta">
                <div class="aw-title-row">
                  <span class="aw-title">含水印语音 (Watermarked · 人耳无感)</span>
                  <span class="aw-status" id="status_wm">就绪 · 2.05s</span>
                </div>
                <div class="aw-track"><div class="aw-fill" id="fill_wm"></div></div>
              </div>
              <div class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></div>
            </div>
          </div>
        </div>

        <div class="bitgrid-wrap">
          <div class="bitgrid-head"><span>嵌入 128-bit 载荷 (16 字节分组)</span><span id="gt_hex_tag"></span></div>
          <div class="bitgrid" id="gt_bits_box"></div>
        </div>
      </div>
    </div>

    <!-- Right Card: Attack & Detector -->
    <div class="card">
      <div class="card-head">
        <h2><span class="step-badge teal">2</span> 信道攻击与盲提取验证 (Attack &amp; Detector)</h2>
        <span class="step-tag">11 类信道失真实时仿真</span>
      </div>

      <div class="chip-bar" id="attack_chips">
        <span class="chip" data-att="none" onclick="pickAttack('none')">Clean 无攻击</span>
        <span class="chip" data-att="rn+lf+ss" onclick="pickAttack('rn+lf+ss')">RN+LF+SS 三合一</span>
        <span class="chip" data-att="opus_24k" onclick="pickAttack('opus_24k')">Opus 24k 通话</span>
        <span class="chip danger" data-att="shift_64" onclick="pickAttack('shift_64')">Shift +64 (4ms)</span>
        <span class="chip danger active" data-att="shift_256" onclick="pickAttack('shift_256')">Shift +256 (16ms 半帧反相)</span>
      </div>

      <div class="row">
        <label class="field" style="flex:1;">完整攻击 / 真实传输失真列表
          <select id="attack_mode" onchange="syncAttackUI(this.value)">
            <optgroup label="论文基准可微攻击">
              <option value="none">Clean (无攻击)</option>
              <option value="rn">RN: 30 dB 高斯白噪声</option>
              <option value="lf">LF: 16阶 4 kHz 巴特沃斯低通滤波</option>
              <option value="ss">SS: 1000 采样点随机抑制</option>
              <option value="rn+lf+ss">RN+LF+SS: 三合一组合攻击</option>
            </optgroup>
            <optgroup label="真实社交编解码与窄带采样 (ffmpeg)">
              <option value="mp3_32k">真实社交压缩: MP3 32 kbps</option>
              <option value="aac_32k">真实社交压缩: AAC 32 kbps</option>
              <option value="opus_24k">真实语音通话: Opus 24 kbps</option>
              <option value="resample_8k">电话窄带重采样: 8 kHz</option>
            </optgroup>
            <optgroup label="真实裁剪去同步攻击">
              <option value="shift_64">真实裁剪去同步: Shift +64 (4 ms)</option>
              <option value="shift_256" selected>真实半帧反相去同步: Shift +256 (16 ms)</option>
            </optgroup>
          </select>
        </label>
        <button id="btn_detect" class="btn-teal" onclick="runDetect()" disabled>攻击并盲提取 (Attack &amp; Detect)</button>
      </div>

      <div class="metrics" id="detect_kpis" style="display:none;">
        <div class="kpi" id="kpi_ber_card"><div class="lbl">误码率 BER</div><div class="val" id="kpi_ber">-</div></div>
        <div class="kpi" id="kpi_acc_card"><div class="lbl">比特准确率</div><div class="val" id="kpi_acc">-</div></div>
        <div class="kpi" id="kpi_text_card"><div class="lbl">提取文本还原</div><div class="val" id="kpi_text" style="font-size:15px;">-</div></div>
      </div>

      <div id="detect_box" style="display:none;">
        <div class="audio-stack">
          <div class="audio-widget warn" id="player_att">
            <audio id="audio_att" class="native-hidden"></audio>
            <div class="aw-top">
              <button type="button" class="play-btn" id="btn_play_att" onclick="toggleAudio('att')">▶</button>
              <div class="aw-meta">
                <div class="aw-title-row">
                  <span class="aw-title">受攻击后待测语音 (Attacked Audio)</span>
                  <span class="aw-status" id="status_att">就绪 · 2.05s</span>
                </div>
                <div class="aw-track"><div class="aw-fill" id="fill_att"></div></div>
              </div>
              <div class="eq-bars"><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span><span class="eq-bar"></span></div>
            </div>
          </div>
        </div>

        <div class="bitgrid-wrap">
          <div class="bitgrid-head">
            <span>逐比特盲提取比对 (绿=正确, 橙红=误码)</span>
            <span id="err_count_tag"></span>
          </div>
          <div class="bitgrid" id="pred_bits_box"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Section 3: Residual Visualization -->
  <div class="card" id="plot_card" style="display:none;">
    <div class="card-head">
      <h2><span class="step-badge">3</span> 时域水印残差包络与 STFT 频谱可视化</h2>
      <span class="step-tag">4 kHz 语音频带能量聚焦检验</span>
    </div>
    <img id="embed_plot" class="plot" alt="Watermark residual visualization" />
  </div>

  <!-- Section 4: Desync Comparison -->
  <div class="card">
    <div class="card-head">
      <h2><span class="step-badge rust">4</span> 真实失真对照演示：原文 Model A-V2 vs 改进 Model A-Plus 抗去同步对比</h2>
      <span class="step-tag">同音频同文本控制变量实时跑分</span>
    </div>
    <div class="row" style="margin-bottom:4px;">
      <button id="btn_cmp" class="btn-rust" onclick="runCompare()">一键运行 A-V2 vs A-Plus 真实失真对照实验</button>
      <span id="cmp_status" style="font-size:13px; color:var(--muted); font-weight:600;"></span>
    </div>
    <table id="cmp_table" style="display:none;">
      <thead>
        <tr>
          <th>模型版本</th><th>SNR (dB)</th><th>Clean BER</th><th>RN+LF+SS BER</th>
          <th>Opus 24k BER</th><th>Shift +64 (4ms) BER</th><th>Shift +256 (16ms) BER</th>
        </tr>
      </thead>
      <tbody id="cmp_tbody"></tbody>
    </table>
  </div>
</div>

<script>
let currentSessionId = null;
const playerAnim = {};

window.addEventListener("DOMContentLoaded", async () => {
  try {
    const res = await fetch("/api/samples");
    const info = await res.json();
    const pill = document.getElementById("hero_models_pill");
    const banner = document.getElementById("missing_ckpt_banner");
    const loaded = info.models || [];
    pill.textContent = `${loaded.length} / 4 组模型就绪`;
    if (loaded.length === 0) {
      banner.style.display = "block";
      banner.textContent = "未检测到模型权重：请从 README 提供的网盘下载 best.pt 并放入 checkpoints/{A-V1,A-V2,B,A-Plus}/best.pt 后重启 python app.py。";
    }
  } catch (_) {}
});

function syncVariantUI(v) {
  document.querySelectorAll("#model_pills .model-pill").forEach(el => {
    el.classList.toggle("active", el.dataset.var === v);
  });
}
function pickVariant(v) {
  const sel = document.getElementById("variant");
  sel.value = v;
  syncVariantUI(v);
}

function syncAttackUI(m) {
  document.querySelectorAll("#attack_chips .chip").forEach(el => {
    el.classList.toggle("active", el.dataset.att === m);
  });
}
function pickAttack(m) {
  const sel = document.getElementById("attack_mode");
  sel.value = m;
  syncAttackUI(m);
}

function stopAudioAnim(kind) {
  if (playerAnim[kind]) {
    cancelAnimationFrame(playerAnim[kind]);
    delete playerAnim[kind];
  }
  const aud = document.getElementById("audio_" + kind);
  if (aud) { try { aud.pause(); aud.currentTime = 0; } catch (_) {} }
  const box = document.getElementById("player_" + kind);
  const btn = document.getElementById("btn_play_" + kind);
  const fill = document.getElementById("fill_" + kind);
  const st = document.getElementById("status_" + kind);
  if (box) box.classList.remove("playing");
  if (btn) btn.textContent = "▶";
  if (fill) fill.style.width = "0%";
  if (st) st.textContent = "就绪 · 2.05s";
}

function toggleAudio(kind) {
  const box = document.getElementById("player_" + kind);
  if (box && box.classList.contains("playing")) {
    stopAudioAnim(kind);
    return;
  }
  ["orig", "wm", "att"].forEach(k => { if (k !== kind) stopAudioAnim(k); });

  const aud = document.getElementById("audio_" + kind);
  const btn = document.getElementById("btn_play_" + kind);
  const fill = document.getElementById("fill_" + kind);
  const st = document.getElementById("status_" + kind);
  if (!aud || !aud.src) return;

  box.classList.add("playing");
  btn.textContent = "❚❚";
  try { aud.currentTime = 0; aud.play().catch(() => {}); } catch (_) {}

  const durMs = 2048;
  const t0 = performance.now();
  function tick(now) {
    const elapsed = now - t0;
    const frac = Math.min(1.0, elapsed / durMs);
    fill.style.width = (frac * 100).toFixed(1) + "%";
    st.textContent = `播放中 ${(frac * 2.05).toFixed(2)}s / 2.05s`;
    if (frac < 1.0 && box.classList.contains("playing")) {
      playerAnim[kind] = requestAnimationFrame(tick);
    } else {
      stopAudioAnim(kind);
    }
  }
  playerAnim[kind] = requestAnimationFrame(tick);
}

function formatGroupedBits(bitsStr, gtStr) {
  let html = "";
  for (let i = 0; i < bitsStr.length; i += 8) {
    html += '<span class="byte-grp">';
    for (let j = i; j < Math.min(i + 8, bitsStr.length); j++) {
      const b = bitsStr[j];
      if (!gtStr) {
        html += `<span class="bit-ok">${b}</span>`;
      } else {
        html += b === gtStr[j] ? `<span class="bit-ok">${b}</span>` : `<span class="bit-err">${b}</span>`;
      }
    }
    html += "</span>";
  }
  return html;
}

async function runEmbed() {
  const btn = document.getElementById("btn_embed");
  const varVal = document.getElementById("variant").value;
  syncVariantUI(varVal);
  btn.disabled = true; btn.textContent = "嵌入中...";
  ["orig", "wm", "att"].forEach(stopAudioAnim);
  document.getElementById("detect_kpis").style.display = "none";
  document.getElementById("detect_box").style.display = "none";
  document.getElementById("pred_bits_box").innerHTML = "";
  document.getElementById("audio_att").removeAttribute("src");
  document.getElementById("kpi_ber").textContent = "-";
  document.getElementById("kpi_acc").textContent = "-";
  document.getElementById("kpi_text").textContent = "-";

  try {
    const payload = {
      sample_id: document.getElementById("sample_id").value,
      variant: varVal,
      message: document.getElementById("message").value,
      wav_b64: null
    };
    const f = document.getElementById("wav_file").files[0];
    if (f) {
      payload.wav_b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(f);
      });
    }

    const res = await fetch("/api/embed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Embed error");
    currentSessionId = data.session_id;

    document.getElementById("embed_kpis").style.display = "grid";
    document.getElementById("audio_embed_box").style.display = "block";
    document.getElementById("plot_card").style.display = "block";
    document.getElementById("kpi_snr").textContent = data.snr_db + " dB";
    document.getElementById("kpi_model").textContent = data.variant;
    document.getElementById("audio_orig").src = data.orig_audio;
    document.getElementById("audio_wm").src = data.wm_audio;
    document.getElementById("gt_bits_box").innerHTML = formatGroupedBits(data.bits_str, null);
    document.getElementById("gt_hex_tag").textContent = `“${payload.message}”`;
    document.getElementById("embed_plot").src = data.plot;
    document.getElementById("btn_detect").disabled = false;
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false; btn.textContent = "嵌入数字水印 (Embed)";
  }
}

async function runDetect() {
  if (!currentSessionId) return;
  const btn = document.getElementById("btn_detect");
  const attVal = document.getElementById("attack_mode").value;
  syncAttackUI(attVal);
  stopAudioAnim("att");
  btn.disabled = true; btn.textContent = "提取中...";
  try {
    const res = await fetch("/api/attack_detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId, attack_mode: attVal })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detect error");

    document.getElementById("detect_kpis").style.display = "grid";
    document.getElementById("detect_box").style.display = "block";
    document.getElementById("kpi_ber").textContent = data.ber_pct + "%";
    document.getElementById("kpi_acc").textContent = data.acc_pct + "%";
    document.getElementById("kpi_text").textContent = data.decoded_text || "(binary)";
    const isWarn = data.ber_pct > 10;
    document.getElementById("kpi_ber_card").className = isWarn ? "kpi warn" : "kpi";
    document.getElementById("kpi_text_card").className = isWarn ? "kpi warn" : "kpi";
    document.getElementById("err_count_tag").textContent = `${data.bit_errors} / ${data.total_bits} bit 误码`;
    document.getElementById("audio_att").src = data.att_audio;
    document.getElementById("pred_bits_box").innerHTML = formatGroupedBits(data.pred_bits_str, data.gt_bits_str);
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false; btn.textContent = "攻击并盲提取 (Attack & Detect)";
  }
}

async function runCompare() {
  const btn = document.getElementById("btn_cmp");
  const st = document.getElementById("cmp_status");
  btn.disabled = true; st.textContent = "正在运行实时编解码与去同步对比...";
  try {
    const res = await fetch("/api/compare_desync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_id: document.getElementById("sample_id").value,
        message: document.getElementById("message").value
      })
    });
    const data = await res.json();
    const tbody = document.getElementById("cmp_tbody");
    tbody.innerHTML = "";
    const pill = v => `<span class="${v > 15 ? 'badge-bad' : 'badge-ok'}">${v}%</span>`;
    for (const r of data.results) {
      const a = r.attacks;
      tbody.innerHTML += `<tr>
        <td><b>${r.variant}</b></td>
        <td><b>${r.snr_db} dB</b></td>
        <td>${a["none"].ber_pct}%</td>
        <td>${a["rn+lf+ss"].ber_pct}%</td>
        <td>${a["opus_24k"].ber_pct}%</td>
        <td>${pill(a["shift_64"].ber_pct)}</td>
        <td>${pill(a["shift_256"].ber_pct)}</td>
      </tr>`;
    }
    document.getElementById("cmp_table").style.display = "table";
    st.textContent = `对比完成（样本 ${data.sample_id} · “${data.message}”）`;
    document.getElementById("cmp_table").scrollIntoView({ behavior: "smooth", block: "end" });
  } catch (e) {
    st.textContent = "出错: " + e.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(HTML_PAGE)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
