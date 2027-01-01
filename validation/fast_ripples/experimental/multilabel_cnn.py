"""Development-only multilabel classifier. No study or archive input."""

import os

for v in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(441)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
dev = "cuda" if torch.cuda.is_available() else "cpu"

fs = 2048
freq = np.geomspace(64, 640, 40)
time = np.arange(-96, 97) / fs
wave = np.exp(2j * np.pi * freq[:, None] * time) * np.exp(
    -0.5 * (freq[:, None] * time / 0.92) ** 2
)
wave -= wave.mean(1, keepdims=True)
wave /= np.linalg.norm(wave, axis=1, keepdims=True)
W = torch.tensor(
    np.vstack([wave.real, wave.imag])[:, None], dtype=torch.float32, device=dev
)


@torch.no_grad()
def features(x):
    # Relative time-frequency power. Scale estimated independently within each 500-ms window.
    x = torch.as_tensor(x, dtype=torch.float32, device=dev)
    x = x - x.mean(1, keepdim=True)
    z = nn.functional.conv1d(x[:, None], W, stride=2)
    a, b = z.chunk(2, 1)
    p = a.square() + b.square()
    base = torch.cat([p[:, :, :136], p[:, :, -136:]], 2)
    scale = base.median(dim=2, keepdim=True).values / 0.693147
    r = p[:, :, 144:272] / scale.clamp_min(1e-16)
    return torch.log1p(r)[:, None]


def model():
    return nn.Sequential(
        nn.Conv2d(1, 12, 5, padding=2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 20, 3, padding=1),
        nn.BatchNorm2d(20),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(20, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.AdaptiveMaxPool2d((5, 2)),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(320, 3),
    ).to(dev)


def synth(n, seed, hold=False):
    rng = np.random.default_rng(seed)
    u = lambda a, b: rng.uniform(a, b, (n, 1))
    labels = rng.integers(0, 2, (n, 3))
    t = np.arange(-512, 512)[None, :] / fs
    f = np.fft.rfftfreq(1024, 1 / fs)[None, :]
    bg = np.fft.rfft(rng.normal(size=(n, 1024)))
    scale = (1 + (f / u(3, 45)) ** 2) ** (-u(0.45, 1.4) / 2)
    scale *= 1 / (1 + (f / u(460, 900)) ** 6)
    if hold:
        scale *= 1 + 0.8 * np.exp(-0.5 * ((f - u(100, 480)) / 40) ** 2)
    x = np.fft.irfft(bg * scale)
    for j, (low, high) in enumerate([(85, 245), (255, 490)]):
        fc = u(low, high)
        v = t - u(-0.012, 0.012)
        sd = u(1.2, 4.5) / fc
        env = np.exp(-0.5 * (v / sd) ** (4 if hold else 2))
        phase = 2 * np.pi * (fc * v + u(-0.07, 0.07) * fc * v**2 / sd) + u(0, 6.283)
        amp = np.sqrt(
            np.sum(
                scale**2 * np.exp(-(((f - fc) / (0.14 * fc)) ** 2)),
                axis=1,
                keepdims=True,
            )
            / 512
        )
        x += labels[:, j : j + 1] * amp * 10 ** (u(3, 21) / 20) * env * np.cos(phase)
    v = t - u(-0.009, 0.009)
    sd = u(0.00045, 0.0045)

    def pulse(q):
        if hold:
            return np.exp(-(np.abs(q / sd) ** 1.45)) - 0.45 * np.exp(
                -0.5 * ((q - 2 * sd) / (sd * 1.8)) ** 2
            )
        return np.exp(-0.5 * (q / sd) ** 2) - u(0.15, 0.9) * np.exp(
            -0.5 * ((q - u(0.8, 3) * sd) / (sd * 1.6)) ** 2
        )

    sp = pulse(v)
    for k in [1, 2]:
        sp += (u(0, 1) < 0.24) * pulse(v - k * u(0.002, 0.009)) * u(0.4, 1)
    x += (
        labels[:, 2:]
        * x.std(1, keepdims=True)
        * rng.choice([-1, 1], (n, 1))
        * u(3, 22)
        * sp
    )
    return x.astype("float32"), labels.astype("float32")


def dataset(n, seed, hold):
    xx = []
    yy = []
    for i in range(n):
        x, y = synth(128, seed + i, hold)
        xx.append(features(x).cpu())
        yy.append(torch.tensor(y))
    return torch.cat(xx), torch.cat(yy)


def train(o):
    o.mkdir(parents=True, exist_ok=False)
    print(dev, flush=True)
    X, Y = dataset(96, 44000, False)
    V, T = dataset(16, 55000, True)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for epoch in range(10):
        net.train()
        for ids in torch.randperm(len(X)).split(128):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(X[ids].to(dev)), Y[ids].to(dev)
            )
            loss.backward()
            opt.step()
        print(epoch, loss.item(), flush=True)
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(v.to(dev)).sigmoid().cpu() for v in V.split(128)]).numpy()
    y = T.numpy()
    # One threshold using only independent-generator development negatives and pure spikes.
    pure = (y[:, 0] == 0) & (y[:, 1] == 0) & (y[:, 2] == 1)
    cut = max(0.5, float(np.quantile(p[pure, 1], 0.95)))
    print(
        "validation AUC",
        roc_auc_score(y, p, average=None),
        "cut",
        cut,
        "pure spikes",
        pure.sum(),
    )
    torch.save(
        {"weights": net.state_dict(), "cut": cut, "labels": ["ripple", "fr", "spike"]},
        o / "development.pt",
    )
    np.savez(o / "dev_validation.npz", labels=y, prob=p)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)
