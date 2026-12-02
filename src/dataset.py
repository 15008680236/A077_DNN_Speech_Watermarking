"""Dataset loader for 16 kHz mono 32768-sample speech segments."""

import glob
import hashlib
import os
import tempfile
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as sp_signal
import torch
from torch.utils.data import Dataset


def load_audio_mono_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load wav/flac/mp3 via scipy or torchaudio, returning float32 mono array in [-1, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        sr, data = wavfile.read(path)
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            audio = data.astype(np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
    else:
        import torchaudio

        wav_t, sr = torchaudio.load(path)
        if wav_t.shape[0] > 1:
            wav_t = wav_t.mean(dim=0, keepdim=True)
        audio = wav_t.squeeze(0).numpy().astype(np.float32)

    if len(audio) == 0:
        return audio.astype(np.float32)
    if sr != target_sr:
        gcd = np.gcd(sr, target_sr)
        audio = sp_signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    return audio


def trim_long_silences(
    audio: np.ndarray,
    sr: int = 16000,
    threshold_dbfs: float = -35.0,
    min_silence_sec: float = 1.0,
) -> np.ndarray:
    """Remove silence spans longer than `min_silence_sec` below `threshold_dbfs` (Paper Section 5)."""
    amp_thresh = 10.0 ** (threshold_dbfs / 20.0)
    frame_len = int(0.05 * sr)  # 50 ms RMS frames
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return audio
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    is_silent = rms < amp_thresh

    min_silent_frames = int(min_silence_sec / 0.05)
    keep_mask = np.ones(n_frames, dtype=bool)
    run_start = None
    for idx, silent in enumerate(is_silent):
        if silent and run_start is None:
            run_start = idx
        elif not silent and run_start is not None:
            if idx - run_start >= min_silent_frames:
                keep_mask[run_start:idx] = False
            run_start = None
    if run_start is not None and n_frames - run_start >= min_silent_frames:
        keep_mask[run_start:] = False

    kept = frames[keep_mask].reshape(-1)
    tail = audio[n_frames * frame_len :]
    return np.concatenate([kept, tail]) if len(kept) > 0 else audio


class SpeechSegmentDataset(Dataset):
    """Slices speech recordings into fixed 32768-sample segments with random binary watermarks."""

    def __init__(
        self,
        data_dir: str,
        segment_len: int = 32768,
        watermark_len: int = 512,
        sr: int = 16000,
        trim_silence: bool = True,
        max_segments: int | None = None,
        seed: int = 42,
    ):
        self.segment_len = segment_len
        self.watermark_len = watermark_len
        self.sr = sr
        self.rng = np.random.default_rng(seed)

        cache_key = hashlib.md5(
            f"v2_peak085|{os.path.abspath(data_dir)}|{segment_len}|{sr}|{trim_silence}|{max_segments}".encode()
        ).hexdigest()[:12]
        cache_path = os.path.join(tempfile.gettempdir(), f"a077_segs_{cache_key}.npy")

        if os.path.exists(cache_path):
            self.segments = np.load(cache_path, mmap_mode=None)
            return

        patterns = ("**/*.wav", "**/*.flac")
        files: list[str] = []
        for pat in patterns:
            files.extend(glob.glob(os.path.join(data_dir, pat), recursive=True))
        files = sorted(f for f in files if not os.path.basename(f).startswith("._"))

        seg_list: list[np.ndarray] = []
        for fpath in files:
            try:
                audio = load_audio_mono_16k(fpath, target_sr=sr)
            except Exception:
                continue
            if len(audio) < segment_len:
                continue
            if trim_silence:
                audio = trim_long_silences(audio, sr=sr)
            n_seg = len(audio) // segment_len
            for i in range(n_seg):
                seg = audio[i * segment_len : (i + 1) * segment_len]
                # Skip near-silent segments
                if np.sqrt(np.mean(seg ** 2)) < 1e-3:
                    continue
                seg_peak = float(np.max(np.abs(seg)))
                if seg_peak > 1e-6:
                    seg = (seg / seg_peak) * 0.85
                seg_list.append(seg.astype(np.float32))
                if max_segments is not None and len(seg_list) >= max_segments:
                    break
            if max_segments is not None and len(seg_list) >= max_segments:
                break

        if not seg_list:
            raise RuntimeError(f"No valid 32768-sample speech segments found in {data_dir}")

        self.segments = np.stack(seg_list, axis=0)
        np.save(cache_path, self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seg = torch.from_numpy(self.segments[idx]).unsqueeze(0)  # [1, 32768]
        wm = torch.from_numpy(
            self.rng.integers(0, 2, size=self.watermark_len).astype(np.float32)
        )
        return seg, wm
