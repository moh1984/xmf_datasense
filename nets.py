"""PyTorch models: related-work DL baselines + fusion networks."""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


# ---------------- related-work DL baselines (Firouzi et al. 2025 model families) -------------
class MLP(nn.Module):
    def __init__(self, d, k, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, k))
    def forward(self, x): return self.f(x)


class CNN1D(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(8))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, k))
    def forward(self, x): return self.h(self.c(x.unsqueeze(1)))


class LSTMNet(nn.Module):
    """Features treated as a sequence (as in the DataSense benchmark)."""
    def __init__(self, d, k, h=64):
        super().__init__()
        self.l = nn.LSTM(1, h, batch_first=True); self.o = nn.Linear(h, k)
    def forward(self, x):
        _, (hn, _) = self.l(x.unsqueeze(-1)); return self.o(hn[-1])


class CNNLSTM(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.l = nn.LSTM(32, 64, batch_first=True); self.o = nn.Linear(64, k)
    def forward(self, x):
        z = self.c(x.unsqueeze(1)).transpose(1, 2); _, (hn, _) = self.l(z); return self.o(hn[-1])


# ---------------- CKAN-AFG (compact KAN, Frontiers 2026) re-implementation -------------------
class FastKANConv1d(nn.Module):
    """FastKAN-style conv: Gaussian RBF basis expansion followed by a Conv1d."""
    def __init__(self, cin, cout, grid=3, k=3):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-1, 1, grid))
        self.inv = (grid - 1) / 2.0
        self.base = nn.Conv1d(cin, cout, k, padding=k // 2)
        self.spl = nn.Conv1d(cin * grid, cout, k, padding=k // 2)
    def forward(self, x):
        b = torch.exp(-((x.unsqueeze(2) - self.grid.view(1, 1, -1, 1)) * self.inv) ** 2)
        b = b.flatten(1, 2)
        return self.base(F.silu(x)) + self.spl(b)


class KANLinear(nn.Module):
    def __init__(self, din, dout, grid=5):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-1, 1, grid)); self.inv = (grid - 1) / 2.0
        self.base = nn.Linear(din, dout); self.spl = nn.Linear(din * grid, dout)
    def forward(self, x):
        b = torch.exp(-((x.unsqueeze(-1) - self.grid) * self.inv) ** 2).flatten(1)
        return self.base(F.silu(x)) + self.spl(b)


class CKANAFG(nn.Module):
    def __init__(self, d, k, ch=64):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)
        self.stem = nn.Sequential(FastKANConv1d(1, ch), nn.BatchNorm1d(ch), nn.SiLU())
        self.b1, self.b2 = FastKANConv1d(ch, ch), FastKANConv1d(ch, ch)
        self.rs = nn.Parameter(torch.tensor(0.5)); self.drop = nn.Dropout(0.1)
        self.att = nn.MultiheadAttention(ch, 4, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(ch, ch // 4), nn.SiLU(), nn.Linear(ch // 4, ch), nn.Sigmoid())
        self.pool = nn.AdaptiveAvgPool1d(8); self.ln = nn.LayerNorm(ch * 8)
        self.cls = KANLinear(ch * 8, k)
    def forward(self, x):
        z = self.stem(torch.tanh(self.bn(x)).unsqueeze(1))
        z = z + self.rs * self.b2(self.drop(F.silu(self.b1(z))))
        t = z.transpose(1, 2); a, _ = self.att(t, t, t); z = (t + a).transpose(1, 2)
        z = z * self.gate(z.mean(-1)).unsqueeze(-1)
        z = self.drop(F.silu(self.ln(self.pool(z).flatten(1))))
        return self.cls(torch.tanh(z))


# ---------------- fusion networks ----------------
class LateFusion(nn.Module):
    """Separate per-modality classifiers, logits averaged (decision-level fusion)."""
    def __init__(self, dims, k):
        super().__init__(); self.m = nn.ModuleList([MLP(d, k, 64) for d in dims])
    def forward(self, *xs): return torch.stack([m(x) for m, x in zip(self.m, xs)]).mean(0)


class CrossAttnFusion(nn.Module):
    """Supervised adaptation of Pinto et al. (2026) dual cross-attention between sensor
    and network latent tokens (their VAE-LSTM encoders replaced by feature tokenizers)."""
    def __init__(self, dn, ds, k, e=32):
        super().__init__()
        self.tn = nn.Parameter(torch.randn(dn, e) * 0.1); self.bn = nn.Parameter(torch.zeros(dn, e))
        self.ts = nn.Parameter(torch.randn(ds, e) * 0.1); self.bs = nn.Parameter(torch.zeros(ds, e))
        self.n2s = nn.MultiheadAttention(e, 4, batch_first=True); self.s2n = nn.MultiheadAttention(e, 4, batch_first=True)
        self.o = nn.Sequential(nn.LayerNorm(2 * e), nn.Linear(2 * e, 64), nn.ReLU(), nn.Linear(64, k))
    def forward(self, xn, xs):
        n = xn.unsqueeze(-1) * self.tn + self.bn; s = xs.unsqueeze(-1) * self.ts + self.bs
        a, _ = self.n2s(n, s, s); b, _ = self.s2n(s, n, n)
        return self.o(torch.cat([(n + a).mean(1), (s + b).mean(1)], -1))


class GatedXMF(nn.Module):
    """Proposed neural variant: per-view encoders + softmax modality gate (interpretable)."""
    def __init__(self, dims, k, h=48):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()) for d in dims])
        self.gate = nn.Linear(h * len(dims), len(dims)); self.o = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, k))
        self.last_gate = None
    def forward(self, *xs):
        hs = [e(x) for e, x in zip(self.enc, xs)]
        g = torch.softmax(self.gate(torch.cat(hs, -1)), -1); self.last_gate = g.detach()
        return self.o((torch.stack(hs, 1) * g.unsqueeze(-1)).sum(1))


def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)


def fit_torch(model, Xtr, ytr, Xva, yva, k, epochs=30, bs=512, lr=1e-3, patience=5, class_weight=True, max_minutes=20):
    """Xtr: list of arrays (one per input view)."""
    Xtr = [torch.tensor(x, dtype=torch.float32) for x in Xtr]; Xva = [torch.tensor(x, dtype=torch.float32) for x in Xva]
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    cw = None
    if class_weight:
        cnt = np.bincount(ytr, minlength=k).astype(float); cw = torch.tensor((cnt.sum() / (k * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad, t0 = -1, None, 0, time.time()
    from sklearn.metrics import f1_score
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(ytr_t))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; opt.zero_grad()
            loss = F.cross_entropy(model(*[x[b] for x in Xtr]), ytr_t[b], weight=cw); loss.backward(); opt.step()
        pv = predict_torch(model, Xva).argmax(1); f = f1_score(yva, pv, average="macro")
        if f > best: best, bad, best_state = f, 0, {kk: v.clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
        if (time.time() - t0) / 60 > max_minutes: break
    model.load_state_dict(best_state); return model


@torch.no_grad()
def predict_torch(model, X, bs=4096):
    model.eval()
    X = [x if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32) for x in X]
    out = [torch.softmax(model(*[x[i:i + bs] for x in X]), -1) for i in range(0, len(X[0]), bs)]
    return torch.cat(out).numpy()
