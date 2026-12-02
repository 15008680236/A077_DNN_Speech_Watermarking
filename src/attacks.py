"""Differentiable training-time attacks, real-world codec attacks, and proxy attacks."""

import os
import shutil
import subprocess
import tempfile
import numpy as np
import scipy.signal as sp_signal
import scipy.io.wavfile as wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class RandomNoiseAttack(nn.Module):
    """Additive Gaussian noise attack calibrated to 30 dB SNR (Paper Section 4.1)."""

    def __init__(self, alpha: float = 0.009, target_snr_db: float | None = 30.0):
        super().__init__()
        self.alpha = alpha
        self.target_snr_db = target_snr_db

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.target_snr_db is not None:
            sig_rms = wav.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            sigma = sig_rms * (10.0 ** (-self.target_snr_db / 20.0))
            return wav + sigma * torch.randn_like(wav)
        return wav + self.alpha * torch.randn_like(wav)


class ButterworthLowPassAttack(nn.Module):
    """Fixed 16th-order Butterworth low-pass FIR convolution layer (Paper Section 4.2)."""

    def __init__(
        self,
        cutoff_hz: float = 4000.0,
        order: int = 16,
        sr: int = 16000,
        fir_len: int = 129,
    ):
        super().__init__()
        self.cutoff_hz = cutoff_hz
        self.order = order
        self.sr = sr
        self.fir_len = fir_len

        kernel = self._compute_impulse_response(cutoff_hz, order, sr, fir_len)
        # Register as non-trainable buffer of shape [1, 1, fir_len]
        self.register_buffer("kernel", torch.from_numpy(kernel).view(1, 1, -1))

    @staticmethod
    def _compute_impulse_response(
        cutoff_hz: float, order: int, sr: int, fir_len: int
    ) -> np.ndarray:
        sos = sp_signal.butter(order, cutoff_hz / (sr / 2.0), btype="low", output="sos")
        impulse = np.zeros(fir_len, dtype=np.float32)
        # Center the impulse so symmetric reflection padding preserves phase alignment cleanly
        # or place at index 0 for causal impulse response (matching Section 4.2 h(t)*u(t)).
        # Using causal impulse at index 0 flipped for conv1d cross-correlation:
        impulse[0] = 1.0
        h = sp_signal.sosfilt(sos, impulse).astype(np.float32)
        # Reverse h because F.conv1d computes cross-correlation, whereas Eq. (15) is convolution
        return h[::-1].copy()

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # Causal padding on the left by (fir_len - 1) so output length matches input length
        padded = F.pad(wav, (self.fir_len - 1, 0), mode="reflect")
        return F.conv1d(padded, self.kernel.to(dtype=wav.dtype, device=wav.device))


class SampleSuppressionAttack(nn.Module):
    """Zero out `num_samples` randomly chosen samples per clip (Paper Section 4.3)."""

    def __init__(self, num_samples: int = 1000):
        super().__init__()
        self.num_samples = num_samples

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        bsz, ch, length = wav.shape
        k = min(self.num_samples, length)
        mask = torch.ones((bsz, 1, length), device=wav.device, dtype=wav.dtype)
        # Sample k unique indices per batch element
        rand_scores = torch.rand((bsz, length), device=wav.device)
        idx = rand_scores.topk(k, dim=1).indices
        mask.scatter_(2, idx.unsqueeze(1), 0.0)
        return wav * mask


class AttackPipeline(nn.Module):
    """Paper Section 3.3 & 7 attack pipeline (independent per-sample attack probability)."""

    def __init__(
        self,
        p_rn: float = 0.25,
        p_lf: float = 0.25,
        p_ss: float = 0.25,
        rn_alpha: float = 0.009,
        lf_cutoff: float = 4000.0,
        lf_order: int = 16,
        ss_samples: int = 1000,
    ):
        super().__init__()
        self.p_rn = p_rn
        self.p_lf = p_lf
        self.p_ss = p_ss
        self.rn = RandomNoiseAttack(alpha=rn_alpha)
        self.lf = ButterworthLowPassAttack(cutoff_hz=lf_cutoff, order=lf_order)
        self.ss = SampleSuppressionAttack(num_samples=ss_samples)

    def _apply_prob(self, wav: torch.Tensor, fn: nn.Module, p: float) -> torch.Tensor:
        if p <= 0.0:
            return wav
        if p >= 1.0:
            return fn(wav)
        bsz = wav.shape[0]
        apply_mask = (torch.rand(bsz, 1, 1, device=wav.device) < p).to(wav.dtype)
        attacked = fn(wav)
        return apply_mask * attacked + (1.0 - apply_mask) * wav

    def forward(self, wav: torch.Tensor, mode: str = "train") -> torch.Tensor:
        if mode == "train":
            wav = self._apply_prob(wav, self.rn, self.p_rn)
            wav = self._apply_prob(wav, self.lf, self.p_lf)
            wav = self._apply_prob(wav, self.ss, self.p_ss)
            return wav
        if mode == "none":
            return wav
        if mode == "rn":
            return self.rn(wav)
        if mode == "lf":
            return self.lf(wav)
        if mode == "ss":
            return self.ss(wav)
        if mode == "rn+lf+ss":
            return self.ss(self.lf(self.rn(wav)))
        raise ValueError(f"Unknown attack mode: {mode}")


class DifferentiableRealWorldProxyAttack(nn.Module):
    """Differentiable proxy attacks simulating codecs, bandwidth limits, gain, and desync for A-Plus."""

    def __init__(self, sr: int = 16000, max_shift: int = 128):
        super().__init__()
        self.sr = sr
        self.max_shift = max_shift
        self.cutoffs = [2800.0, 3200.0, 3600.0, 4000.0, 4800.0]
        self.lpfs = nn.ModuleList(
            [ButterworthLowPassAttack(cutoff_hz=c, order=12, sr=sr, fir_len=97) for c in self.cutoffs]
        )

    def forward(self, wav: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        bsz, _, length = wav.shape
        out = wav

        # 0) Mild random amplitude/gain scaling (0.85..1.15)
        if torch.rand(1).item() < p:
            gain = 0.85 + 0.30 * torch.rand((bsz, 1, 1), device=out.device, dtype=out.dtype)
            out = out * gain

        # 1) Random bandwidth truncation (simulating narrowband / codec LPF)
        if torch.rand(1).item() < p:
            lpf = self.lpfs[int(torch.randint(0, len(self.lpfs), (1,)).item())]
            out = lpf(out)

        # 2) Spectral quantization / MDCT-like high-frequency masking noise proxy
        if torch.rand(1).item() < p:
            win = torch.hann_window(512, periodic=True, device=out.device, dtype=out.dtype)
            spec = torch.stft(out.squeeze(1), n_fft=512, hop_length=256, window=win, return_complex=True)
            freq_bins = spec.shape[1]
            cutoff_bin = int(torch.randint(85, 170, (1,)).item())
            taper = torch.ones((1, freq_bins, 1), device=out.device, dtype=out.dtype)
            taper[:, cutoff_bin:, :] = 0.25
            noise_scale = 0.025 * spec.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)
            noisy_spec = spec * taper + noise_scale * torch.complex(
                torch.randn_like(spec.real), torch.randn_like(spec.imag)
            )
            rec = torch.istft(noisy_spec, n_fft=512, hop_length=256, window=win, length=length)
            out = rec.unsqueeze(1)

        # 3) Time-shift desynchronization (±max_shift samples)
        if self.max_shift > 0 and torch.rand(1).item() < p:
            shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item())
            if shift != 0:
                out = torch.roll(out, shifts=shift, dims=-1)
                if shift > 0:
                    out[:, :, :shift] = 0.0
                else:
                    out[:, :, shift:] = 0.0
        return out


class RealWorldAttacks:
    """Non-differentiable real-world distortion suite via ffmpeg and waveform transforms."""

    @staticmethod
    def _ffmpeg_roundtrip(
        wav_np: np.ndarray,
        sr: int,
        codec_args: list[str],
        ext: str,
        decode_sr: int | None = None,
    ) -> np.ndarray:
        ffmpeg_exe = _resolve_ffmpeg_exe()
        clipped = np.clip(wav_np, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        with tempfile.TemporaryDirectory() as tmpdir:
            in_wav = os.path.join(tmpdir, "in.wav")
            enc_file = os.path.join(tmpdir, f"enc.{ext}")
            out_wav = os.path.join(tmpdir, "out.wav")
            wavfile.write(in_wav, sr, pcm16)

            cmd_enc = [ffmpeg_exe, "-y", "-loglevel", "error", "-i", in_wav] + codec_args + [enc_file]
            subprocess.run(cmd_enc, check=True)

            target_sr = str(decode_sr or sr)
            cmd_dec = [
                ffmpeg_exe, "-y", "-loglevel", "error", "-i", enc_file,
                "-ar", target_sr, "-ac", "1", out_wav,
            ]
            subprocess.run(cmd_dec, check=True)
            out_sr, out_pcm = wavfile.read(out_wav)
            if out_sr != sr:
                # Resample back via ffmpeg if decode_sr differed
                resamp_wav = os.path.join(tmpdir, "resamp.wav")
                subprocess.run(
                    [ffmpeg_exe, "-y", "-loglevel", "error", "-i", out_wav, "-ar", str(sr), "-ac", "1", resamp_wav],
                    check=True,
                )
                _, out_pcm = wavfile.read(resamp_wav)

        out_f = out_pcm.astype(np.float32) / 32768.0
        if len(out_f) >= len(wav_np):
            return out_f[: len(wav_np)]
        padded = np.zeros_like(wav_np, dtype=np.float32)
        padded[: len(out_f)] = out_f
        return padded

    @classmethod
    def apply(cls, wav_batch: torch.Tensor, attack_name: str, sr: int = 16000) -> torch.Tensor:
        """Apply a named real-world attack to a [B, 1, T] tensor (returns tensor on same device)."""
        device = wav_batch.device
        dtype = wav_batch.dtype
        wav_np = wav_batch.detach().cpu().squeeze(1).numpy()

        if attack_name.startswith("shift_"):
            shift = int(attack_name.split("_")[1])
            rolled = np.roll(wav_np, shift=shift, axis=-1)
            if shift > 0:
                rolled[:, :shift] = 0.0
            elif shift < 0:
                rolled[:, shift:] = 0.0
            return torch.from_numpy(rolled).unsqueeze(1).to(device=device, dtype=dtype)

        if attack_name == "mp3_64k":
            args, ext = ["-c:a", "libmp3lame", "-b:a", "64k"], "mp3"
        elif attack_name == "mp3_32k":
            args, ext = ["-c:a", "libmp3lame", "-b:a", "32k"], "mp3"
        elif attack_name == "aac_64k":
            args, ext = ["-c:a", "aac", "-b:a", "64k"], "m4a"
        elif attack_name == "aac_32k":
            args, ext = ["-c:a", "aac", "-b:a", "32k"], "m4a"
        elif attack_name == "opus_24k":
            args, ext = ["-c:a", "libopus", "-b:a", "24k"], "opus"
        elif attack_name == "opus_16k":
            args, ext = ["-c:a", "libopus", "-b:a", "16k"], "opus"
        elif attack_name == "resample_8k":
            out_list = [
                cls._ffmpeg_roundtrip(w, sr, ["-ar", "8000", "-ac", "1", "-c:a", "pcm_s16le"], "wav", decode_sr=8000)
                for w in wav_np
            ]
            return torch.from_numpy(np.stack(out_list, axis=0)).unsqueeze(1).to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported real-world attack: {attack_name}")

        out_list = [cls._ffmpeg_roundtrip(w, sr, args, ext) for w in wav_np]
        return torch.from_numpy(np.stack(out_list, axis=0)).unsqueeze(1).to(device=device, dtype=dtype)
