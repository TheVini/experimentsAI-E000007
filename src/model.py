import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_twn(w):
    """Ternary Weight Networks (Li & Liu 2016): threshold 0.7 * mean|w|, scale = mean |w| of the kept weights."""
    a = w.abs()
    delta = 0.7 * a.mean()
    mask = (a > delta).float()
    alpha = (a * mask).sum() / mask.sum().clamp_min(1.0)
    return alpha * torch.sign(w) * mask


def quant_absmean(w):
    """BitNet b1.58 absmean quantization (Ma et al. 2024): scale = mean|w|, weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


QUANT = {"fp": None, "twn": quant_twn, "absmean": quant_absmean, "absmean_w15": quant_absmean}


class QConv(nn.Conv2d):
    def __init__(self, *a, quant=None, **k):
        super().__init__(*a, **k)
        self.quant = quant

    def forward(self, x):
        w = self.weight if self.quant is None else ste(self.weight, self.quant(self.weight.float()).to(self.weight.dtype))
        return self._conv_forward(x, w, self.bias)


class QLinear(nn.Linear):
    def __init__(self, *a, quant=None, **k):
        super().__init__(*a, **k)
        self.quant = quant

    def forward(self, x):
        w = self.weight if self.quant is None else ste(self.weight, self.quant(self.weight.float()).to(self.weight.dtype))
        return F.linear(x, w, self.bias)


ARMS = {  # (quantizer, width multiplier)
    "fp": ("fp", 1.0),
    "twn": ("twn", 1.0),
    "absmean": ("absmean", 1.0),
    "absmean_w15": ("absmean", 1.5),
}


class Net(nn.Module):
    """Same CNN as E000001-E000004 (conv 64-64-128-128, 2-layer head of width 256, classifier). In ternary arms every layer except the
    first conv and the final classifier has ternary weights (activations stay in bf16/fp32). `absmean_w15` is 1.5x wider."""

    def __init__(self, arm, init_mult=1.0):
        super().__init__()
        qname, wm = ARMS[arm]
        q = QUANT[qname]
        c = lambda n: int(round(n * wm))
        def block(cin, cout, pool, quant):
            L = [QConv(cin, cout, 3, padding=1, bias=False, quant=quant), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])
        self.trunk = nn.Sequential(*block(3, c(64), False, None), *block(c(64), c(64), True, q),
                                   *block(c(64), c(128), True, q), *block(c(128), c(128), True, q),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        w = c(256)
        self.head = nn.Sequential(QLinear(c(128), w, quant=q), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                                  QLinear(w, w, quant=q), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(w, 10)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_mult / math.sqrt(m.in_features)); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))


def weight_counts(arm):
    """(ternary weights, full-precision weights) for the model; the ternary ones need log2(3) = 1.58 bits each."""
    m = Net(arm)
    t = sum(l.weight.numel() for l in m.modules() if isinstance(l, (QConv, QLinear)) and l.quant is not None)
    tot = sum(p.numel() for p in m.parameters())
    return t, tot - t
