"""Training / evaluation utilities shared by the experiment scripts."""

import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .probe import HallucinationProbe, supcon_loss


# ── data ──────────────────────────────────────────────────────────────────────

class ActivationData:
    def __init__(self, data_dir, extra_dirs=()):
        self.dirs = [data_dir] + [d for d in extra_dirs if os.path.exists(os.path.join(d, "samples.jsonl"))]
        self.meta = [json.loads(l) for d in self.dirs for l in open(os.path.join(d, "samples.jsonl"), encoding="utf-8")]
        lab = np.array([m["label"] for m in self.meta])
        self.keep = np.where(lab >= 0)[0]                    # drop abstentions
        self.y = lab[self.keep]
        self.source = np.array([self.meta[i]["source"] for i in self.keep])
        self.entropy_mean = np.array([self.meta[i]["entropy_mean"] for i in self.keep])
        self.entropy_max = np.array([self.meta[i]["entropy_max"] for i in self.keep])
        self.perplexity = np.array([-self.meta[i]["logprob_mean"] for i in self.keep])   # log-perplexity
        self.length = np.array([self.meta[i]["n_tokens"] for i in self.keep], dtype=float)
        self._cache = {}

    def raw(self, pooling):
        if pooling not in self._cache:
            full = torch.cat([torch.load(os.path.join(d, f"{pooling}.pt")) for d in self.dirs])
            self._cache[pooling] = full[torch.from_numpy(self.keep)]
        return self._cache[pooling]

    def X(self, pooling, layers):
        t = self.raw(pooling)[:, layers, :].float()
        return t.reshape(len(t), -1).numpy()

    @property
    def n_layers(self):
        return self.raw("resp_mean").shape[1]

    def split(self, seed, val_frac=0.15, test_frac=0.15, subset=None):
        idx = np.arange(len(self.y)) if subset is None else subset
        strat = np.char.add(self.source[idx], self.y[idx].astype(str))
        tr, te = train_test_split(idx, test_size=test_frac, stratify=strat, random_state=seed)
        strat_tr = np.char.add(self.source[tr], self.y[tr].astype(str))
        tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), stratify=strat_tr, random_state=seed)
        for src, k in getattr(self, "oversample", {}).items():     # repeat rare sources in the TRAIN split only
            extra = tr[self.source[tr] == src]
            tr = np.concatenate([tr] + [extra] * (int(k) - 1))
        return tr, va, te


# ── models ────────────────────────────────────────────────────────────────────

def train_mlp(Xtr, ytr, Xva, yva, cfg, seed, device="cuda", supcon_weight=None, hidden_dims=None, verbose=False):
    tc, pc = cfg["training"], cfg["probe"]
    sw = tc.get("supcon_weight", 0.0) if supcon_weight is None else supcon_weight
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr_t, Xva_t = torch.tensor(Xtr, device=device), torch.tensor(Xva, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)
    probe = HallucinationProbe(Xtr.shape[1], pc["hidden_dims"] if hidden_dims is None else hidden_dims,
                               pc["dropout"]).to(device)
    probe.set_normalization(Xtr_t.mean(0), Xtr_t.std(0))
    pos_weight = torch.tensor((1 - ytr.mean()) / ytr.mean(), device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(probe.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    best, best_state, bad, best_epoch = -1, None, 0, 0
    g = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(1, tc["epochs"] + 1):
        probe.train()
        perm = torch.randperm(len(ytr), device=device, generator=g)
        for b in range(0, len(ytr), tc["batch_size"]):
            bi = perm[b : b + tc["batch_size"]]
            emb = probe.embed(Xtr_t[bi])
            logits = probe.net[-1](emb).squeeze(-1)
            loss = bce(logits, ytr_t[bi])
            if sw > 0:
                loss = (1 - sw) * loss + sw * supcon_loss(emb, ytr_t[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        auc = roc_auc_score(yva, probe.predict_proba(Xva_t, calibrated=False).cpu().numpy())
        if verbose:
            print(f"  epoch {epoch:3d} val AUROC {auc:.4f}")
        if auc > best:
            best, best_epoch, bad = auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    probe.load_state_dict(best_state)
    probe.eval()
    return probe, best, best_epoch


def mlp_scores(probe, X, device="cuda", calibrated=True):
    with torch.no_grad():
        return probe.predict_proba(torch.tensor(X, device=device), calibrated=calibrated).cpu().numpy()


def mlp_logits(probe, X, device="cuda"):
    with torch.no_grad():
        probe.eval()
        return probe(torch.tensor(X, device=device)).cpu().numpy()


def logreg(Xtr, ytr, C=0.05):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    return clf


# ── calibration / thresholds ──────────────────────────────────────────────────

def fit_platt(logits, y):
    """Platt scaling: find (T, b) minimising NLL of sigmoid(logits / T + b) on validation data.
    The offset b removes the shift introduced by class-weighted training; T fixes over/under-confidence."""
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    logT = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.1, max_iter=500)

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(z / logT.exp() + b, t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp()), float(b.detach())


def calibrate(probe, Xva, yva, device="cuda"):
    T, b = fit_platt(mlp_logits(probe, Xva, device), yva)
    probe.temperature.fill_(T)
    probe.calib_bias.fill_(b)
    return T, b


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    conf, acc, cnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if m.sum() > 0:
            conf.append(float(p[m].mean()))
            acc.append(float(y[m].mean()))
            cnt.append(int(m.sum()))
    return conf, acc, cnt


def gate_metrics(y, p, thr):
    flag = p >= thr
    correct = y == 0
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "fir": float(flag[correct].mean()) if correct.any() else 0.0,      # correct answers wrongly refused
        "intervened": float(flag.mean()),
        "accuracy_of_answered": float(correct[~flag].mean()) if (~flag).any() else float("nan"),
    }


def choose_threshold(y, p, max_fir):
    """Maximise F1 subject to FIR <= max_fir (validation data)."""
    best_t, best_f1 = None, -1
    for t in np.unique(np.round(p, 4)):
        m = gate_metrics(y, p, t)
        if m["fir"] <= max_fir and m["f1"] > best_f1:
            best_t, best_f1 = float(t), m["f1"]
    return best_t if best_t is not None else float(p.max())


def detection_metrics(y, s):
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))}


def selective_curve(y, risk, points=(0.1, 0.25, 0.5, 0.75, 1.0)):
    order = np.argsort(risk, kind="stable")
    correct = (y[order] == 0).astype(float)
    acc = np.cumsum(correct) / np.arange(1, len(y) + 1)
    return {f"{int(c * 100)}%": float(acc[max(0, int(round(c * len(y))) - 1)]) for c in points}, acc


def mean_std(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "runs": [float(v) for v in a]}
