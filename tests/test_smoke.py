"""CPU smoke tests verifying STFT roundtrip, model shapes/params, attack gradient flow, and 1-step training."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from src.attacks import (
    AttackPipeline,
    ButterworthLowPassAttack,
    DifferentiableRealWorldProxyAttack,
    RandomNoiseAttack,
    SampleSuppressionAttack,
)
from src.metrics import compute_ber, compute_snr
from src.models import (
    ModelADetector,
    ModelAEmbedder,
    ModelBDetector,
    ModelBEmbedder,
    count_parameters,
)
from src.stft_utils import stft_forward, stft_inverse


def test_stft_roundtrip() -> None:
    wav = 0.25 * torch.randn(2, 1, 32768)
    stft_2ch, rem = stft_forward(wav)
    assert stft_2ch.shape == (2, 2, 512, 64), f"Unexpected STFT shape: {stft_2ch.shape}"
    rec = stft_inverse(stft_2ch, rem, length=32768)
    assert rec.shape == wav.shape, f"Unexpected iSTFT shape: {rec.shape}"
    snr = compute_snr(wav, rec)
    assert snr > 55.0, f"Roundtrip STFT/iSTFT SNR too low: {snr:.2f} dB"
    print(f"[PASS] STFT/iSTFT roundtrip shape={tuple(stft_2ch.shape)}, SNR={snr:.2f} dB")


def test_models_and_params() -> None:
    emb_a = ModelAEmbedder(watermark_len=512)
    det_a = ModelADetector(watermark_len=512)
    emb_b = ModelBEmbedder(watermark_len=128)
    det_b = ModelBDetector(watermark_len=128)

    pa_e, pa_d = count_parameters(emb_a), count_parameters(det_a)
    pb_e, pb_d = count_parameters(emb_b), count_parameters(det_b)
    print(f"[INFO] Model A params: Embedder={pa_e:,}, Detector={pa_d:,}")
    print(f"[INFO] Model B params: Embedder={pb_e:,}, Detector={pb_d:,}")

    x_stft = torch.randn(2, 2, 512, 64)
    wm_a = torch.randint(0, 2, (2, 512)).float()
    out_a = emb_a(x_stft, wm_a)
    assert out_a.shape == (2, 2, 512, 64)
    logits_a = det_a(out_a)
    assert logits_a.shape == (2, 512)

    x_wav = torch.randn(2, 1, 32768)
    wm_b = torch.randint(0, 2, (2, 128)).float()
    out_b = emb_b(x_wav, wm_b)
    assert out_b.shape == (2, 1, 32768)
    logits_b = det_b(out_b)
    assert logits_b.shape == (2, 128)
    print("[PASS] Model A and Model B shapes & parameter counts verified")


def test_attack_gradients() -> None:
    for name, layer in [
        ("RandomNoise", RandomNoiseAttack(alpha=0.009)),
        ("ButterworthLPF", ButterworthLowPassAttack(cutoff_hz=4000.0, order=16)),
        ("SampleSuppression", SampleSuppressionAttack(num_samples=1000)),
        ("ProxyAttack", DifferentiableRealWorldProxyAttack()),
    ]:
        x = torch.randn(2, 1, 32768, requires_grad=True)
        y = layer(x) if name != "ProxyAttack" else layer(x, p=1.0)
        assert y.shape == x.shape, f"{name} changed shape to {y.shape}"
        loss = (y ** 2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().sum().item() > 0.0, f"{name} blocked gradient flow"
    print("[PASS] Differentiable attack layers preserve shape & gradient flow")


def test_joint_training_steps() -> None:
    wav = 0.2 * torch.randn(2, 1, 32768)
    pipe = AttackPipeline(p_rn=1.0, p_lf=1.0, p_ss=1.0)

    # Model A 1-step
    emb_a = ModelAEmbedder(512)
    det_a = ModelADetector(512)
    opt_a = torch.optim.Adam(list(emb_a.parameters()) + list(det_a.parameters()), lr=1e-4)
    wm_a = torch.randint(0, 2, (2, 512)).float()
    stft_in, rem = stft_forward(wav)
    stft_wm = emb_a(stft_in, wm_a)
    wm_wav_a = stft_inverse(stft_wm, rem, length=32768)
    att_a = pipe(wm_wav_a, mode="train")
    logits_a = det_a(stft_forward(att_a)[0])
    loss_a = F.l1_loss(stft_wm, stft_in) + 2.0 * F.binary_cross_entropy_with_logits(logits_a, wm_a)
    opt_a.zero_grad()
    loss_a.backward()
    opt_a.step()
    assert torch.isfinite(loss_a)
    ber_a = compute_ber(logits_a, wm_a)

    # Model B 1-step
    emb_b = ModelBEmbedder(128)
    det_b = ModelBDetector(128)
    opt_b = torch.optim.Adam(list(emb_b.parameters()) + list(det_b.parameters()), lr=1e-4)
    wm_b = torch.randint(0, 2, (2, 128)).float()
    wm_wav_b = emb_b(wav, wm_b)
    att_b = pipe(wm_wav_b, mode="train")
    logits_b = det_b(att_b)
    loss_b = F.l1_loss(wm_wav_b, wav) + 2.0 * F.binary_cross_entropy_with_logits(logits_b, wm_b)
    opt_b.zero_grad()
    loss_b.backward()
    opt_b.step()
    assert torch.isfinite(loss_b)
    ber_b = compute_ber(logits_b, wm_b)

    print(
        f"[PASS] 1-step joint optimization OK | "
        f"loss_A={loss_a.item():.4f} (BER={ber_a:.2f}), "
        f"loss_B={loss_b.item():.4f} (BER={ber_b:.2f})"
    )


if __name__ == "__main__":
    test_stft_roundtrip()
    test_models_and_params()
    test_attack_gradients()
    test_joint_training_steps()
    print("ALL SMOKE TESTS PASSED")
