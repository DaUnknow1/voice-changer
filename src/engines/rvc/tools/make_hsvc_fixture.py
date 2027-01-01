"""Writes the models and reference results read by rvcn_hsvc_check (include/rvcn/hsvc.hpp, hsvc_voice.hpp).

  make_hsvc_fixture.py OUT_DIR

Needs PyTorch and the reference implementation (pip install hsvc; written against 5.2.6).  Nothing is downloaded: the
model is a small one with random weights and every input is synthetic, so the files hold no voice and no trained weight.

OUT_DIR/model_<rate>.pth   the same weights packaged for 48, 44.1 and 16 kHz (fp16; the 48 kHz one with an index)
OUT_DIR/cases.pt           {"<rate>" / "<rate>_bb": inputs and output of HSVCGenerator, "controls_<n>": control curves}
"""

import os
import sys

import numpy as np
import torch
from hsvc.audio import clean_hsvc_controls, compute_broadband_noise_prob, compute_energy_100hz_torch
from hsvc.vc.index import EmbeddedFeatureIndex
from hsvc.vc.model import HSVCConfig, HSVCGenerator

T = 64  # frames of the model cases


def small_model():
    c = HSVCConfig(
        num_speakers=5, n_erb_bands=48, erb_2d_bins=16, bottleneck_dim=32, hidden_dim=32, spk_dim=64, num_protos=6,
        spec_2d_channels=32,
    )
    m = HSVCGenerator(c)
    # several layers start at zero or at a constant: give every weight something to do
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.add_(torch.randn_like(p) * (0.1 if p.dim() == 1 or float(p.abs().max()) == 0.0 else 0.03))
        for name, p in m.named_parameters():
            p.copy_(p.half().float())
    return m.eval()


def control_curves(n, rng):
    """F0 with pauses, glides, jumps and single frames; confidence; levels."""
    f0 = np.zeros(n, np.float32)
    t = 0
    while t < n:
        t += int(rng.choice([1, 2, 3, 6, 12]))
        k = int(rng.choice([1, 2, 5, 15, 30]))
        a, b = rng.uniform(70, 420, 2)
        e = min(t + k, n)
        if t < n:
            f0[t:e] = np.geomspace(a, a + 0.3 * (b - a), k)[: e - t]
        t = e
    conf = np.where(f0 > 0, rng.uniform(0.3, 1.0, n), rng.uniform(0.0, 0.25, n)).astype(np.float32)
    knots = np.arange(0, n + 8, 8)
    level = np.interp(np.arange(n), knots, rng.uniform(-80, -8, len(knots))).astype(np.float32)
    high = (level - rng.uniform(2, 30, n)).clip(-100, 0).astype(np.float32)
    return f0, conf, level, high


def synthetic_audio(n, kind, rng):
    """16 kHz: harmonic passages and pauses over a noise floor (0, 1), or mostly broadband noise (2)."""
    t = np.arange(n * 160) / 16000.0
    f = 140 * 2 ** (0.4 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / 16000
    voice = sum(np.sin(k * ph) / k for k in range(1, 20))
    gate = np.clip(np.sin(2 * np.pi * 1.1 * t) * 4, 0, 1)
    white = rng.standard_normal(len(t))
    pink = np.zeros_like(white)
    for a in (0.0, 0.9, 0.99):
        y = 0.0
        for i, x in enumerate(white):
            y = a * y + (1 - a) * x
            pink[i] += y
    x = [0.2 * voice * gate + 3e-4 * white, 0.004 * voice * gate + 2e-5 * white, 0.15 * pink + 0.02 * voice * gate * (t > 2)][kind]
    return x.astype(np.float32)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    model = small_model()
    index = EmbeddedFeatureIndex.from_features(rng.standard_normal((400, 768)).astype(np.float32)).to_dict()
    cases = {}

    f0, conf, level, high = control_curves(T, rng)
    content = (torch.randn(T, 768) * 0.3).half()
    bb = torch.from_numpy(np.interp(np.arange(T), [0, 20, 30, 50, 55, T], [0, 0, 1, 1, 0, 0]).astype(np.float32))
    for sr in (48000, 44100, 16000):
        model.adapt_sample_rate(sr)
        model.export_package(f"{out}/model_{sr}.pth", fp16=True, feature_index=index if sr == 48000 else None)
        noise = torch.randn(T * model.config.hop_in).half()
        for name, prob in ((f"{sr}", None), (f"{sr}_bb", bb)):
            c = dict(f0=torch.from_numpy(f0), vuv=torch.from_numpy(conf), energy=torch.from_numpy(level), hf=torch.from_numpy(high))
            with torch.no_grad():
                y = model(
                    content.float()[None], c["f0"][None], c["vuv"][None], c["energy"][None], c["hf"][None],
                    torch.tensor([3]), init_turns=torch.tensor([[0.3]]), source_noise=noise.float()[None],
                    broadband_noise_prob=None if prob is None else prob[None],
                )
            y = (y[0] if isinstance(y, (tuple, list)) else y).reshape(-1).float()
            print(name, tuple(y.shape), "rms %.4f peak %.3f" % (float(y.pow(2).mean().sqrt()), float(y.abs().max())))
            c.update(content=content, noise=noise, out=y.clone())
            if prob is not None:
                c["broadband"] = prob
            cases[name] = c

    for i in range(12):
        n = [401, 300, 400, 64, 15, 9][i % 6]
        audio = torch.from_numpy(synthetic_audio(n, i % 3, rng)).half()
        xt = audio.float()
        e, h = compute_energy_100hz_torch(xt, 16000, n)
        f0, conf, level, high = control_curves(n, rng)
        # the first six with the curves of the sound, the others with the made-up ones (more passages to clean)
        ce, ch = (e[0], h[0]) if i < 6 else (torch.from_numpy(level), torch.from_numpy(high))
        cf, cv, ce2, ch2, _ = clean_hsvc_controls(torch.from_numpy(f0)[None], torch.from_numpy(conf)[None], ce[None], ch[None])
        prob = compute_broadband_noise_prob(xt.numpy(), 16000, n, conf * 0.5, e[0].numpy())
        cases[f"controls_{i}"] = {
            "audio": audio, "energy": e[0].clone(), "hf": h[0].clone(), "f0": torch.from_numpy(f0), "vuv": torch.from_numpy(conf),
            "in_energy": ce.clone(), "in_hf": ch.clone(), "out_f0": cf[0].clone(), "out_vuv": cv[0].clone(),
            "out_energy": ce2[0].clone(), "out_hf": ch2[0].clone(), "broadband": torch.from_numpy(prob),
        }
        print(f"controls_{i}", n, "voiced %d -> %d" % (int((f0 > 0).sum()), int((cf > 1).sum())), "broadband mean %.3f" % prob.mean())
    torch.save(cases, f"{out}/cases.pt")


if __name__ == "__main__":
    main()
