"""Step 2 — full experiment suite + deployed probes for one backbone.

  E1  main MLP probe, 5 seeds (mean ± std), per-dataset breakdown
  E2  baselines: random, entropy (mean/max), perplexity, answer length, logistic-regression probe
  E3  ablations: pooling (incl. pre-generation), layer choice, SupCon loss, linear vs MLP
  E4  cross-dataset generalisation (leave-one-dataset-out)
  E5  layer sweep (linear probe per layer, answer-mean and pre-generation features)
  E6  calibration (temperature scaling, ECE) + threshold under a false-intervention budget
  E7  selective answering curves
  →   deployed checkpoints: answer probe + pre-generation probe (with T and τ inside)

Usage:
    python scripts/run_experiments.py --config configs/qwen2_5_0_5b.yaml
"""

import argparse
import json
import os
import sys
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train_lib import (ActivationData, calibrate, choose_threshold, detection_metrics, ece,  # noqa: E402
                           gate_metrics, logreg, mean_std, mlp_logits, mlp_scores, reliability,
                           selective_curve, train_mlp)
from src.utils import get_device, load_config, save_checkpoint  # noqa: E402


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--quick", action="store_true", help="fewer seeds, for debugging")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mc, tc = cfg["model"], cfg["training"]
    device = get_device()
    tag = os.path.basename(cfg["inference"]["checkpoint_dir"])
    R = os.path.join("results", tag)
    os.makedirs(R, exist_ok=True)
    seeds = tc["seeds"][:2] if args.quick else tc["seeds"]
    abl_seeds = seeds[:3]
    D = ActivationData(cfg["data"]["out_dir"], cfg["data"].get("extra_dirs", []))
    D.oversample = tc.get("oversample", {})
    L = D.n_layers - 1
    sources = sorted(set(D.source))
    log(f"{mc['name']} | {len(D.y)} labelled answers, hallucination rate {D.y.mean():.1%} | layers 0..{L} | {device}")
    out = {"model": mc["name"], "n": int(len(D.y)), "hallucination_rate": float(D.y.mean()),
           "per_source_n": {s: int((D.source == s).sum()) for s in sources},
           "per_source_halluc_rate": {s: float(D.y[D.source == s].mean()) for s in sources}}

    TL = mc["target_layers"]
    Xmain = D.X("resp_mean", TL)

    # ── E1 + E2 + E6 + E7 over seeds ──────────────────────────────────────────
    rows = {k: [] for k in ["mlp", "logreg", "entropy_mean", "entropy_max", "perplexity", "length", "random"]}
    per_src = {s: {"mlp": [], "entropy_mean": [], "perplexity": []} for s in sources}
    calib, gates, sel = [], [], {"mlp": [], "entropy_mean": [], "perplexity": []}
    sel_curves = {}
    for seed in seeds:
        tr, va, te = D.split(seed, tc["val_frac"], tc["test_frac"])
        probe, val_auc, ep = train_mlp(Xmain[tr], D.y[tr], Xmain[va], D.y[va], cfg, seed, device)
        T, B = calibrate(probe, Xmain[va], D.y[va], device)
        p_va = mlp_scores(probe, Xmain[va], device)
        p_te = mlp_scores(probe, Xmain[te], device)
        p_te_raw = mlp_scores(probe, Xmain[te], device, calibrated=False)
        tau = choose_threshold(D.y[va], p_va, tc["max_fir"])
        lr = logreg(Xmain[tr], D.y[tr])
        scores = {"mlp": p_te, "logreg": lr.predict_proba(Xmain[te])[:, 1],
                  "entropy_mean": D.entropy_mean[te], "entropy_max": D.entropy_max[te],
                  "perplexity": D.perplexity[te], "length": D.length[te],
                  "random": np.random.default_rng(seed).random(len(te))}
        for k, s in scores.items():
            rows[k].append(detection_metrics(D.y[te], s))
        for s in sources:
            m = D.source[te] == s
            for k in per_src[s]:
                per_src[s][k].append(detection_metrics(D.y[te][m], scores[k][m])["auroc"])
        calib.append({"T": T, "bias": B, "ece_before": ece(D.y[te], p_te_raw), "ece_after": ece(D.y[te], p_te)})
        gates.append(gate_metrics(D.y[te], p_te, tau))
        for k in sel:
            pts, curve = selective_curve(D.y[te], scores[k])
            sel[k].append(pts)
            if seed == seeds[0]:
                sel_curves[k] = curve
        if seed == seeds[0]:
            roc_data = {k: roc_curve(D.y[te], scores[k]) for k in ["mlp", "logreg", "entropy_mean", "perplexity"]}
            rel = {"before": reliability(D.y[te], p_te_raw), "after": reliability(D.y[te], p_te)}
            op_table = [gate_metrics(D.y[te], p_te, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)] + \
                       [dict(gate_metrics(D.y[te], p_te, tau), deployed=True)]
        log(f"seed {seed}: MLP test AUROC {rows['mlp'][-1]['auroc']:.4f} (val {val_auc:.4f}, epoch {ep}) | "
            f"entropy {rows['entropy_mean'][-1]['auroc']:.4f} | ppl {rows['perplexity'][-1]['auroc']:.4f} | "
            f"logreg {rows['logreg'][-1]['auroc']:.4f} | T={T:.2f} b={B:+.2f} tau={tau:.3f}")

    out["E1_E2_detection"] = {k: {m: mean_std([r[m] for r in v]) for m in ("auroc", "auprc")} for k, v in rows.items()}
    out["E1_per_source_auroc"] = {s: {k: mean_std(v) for k, v in d.items()} for s, d in per_src.items()}
    out["E6_calibration"] = {k: mean_std([c[k] for c in calib]) for k in ("T", "bias", "ece_before", "ece_after")}
    out["E6_gate_at_calibrated_threshold"] = {k: mean_std([g[k] for g in gates]) for k in gates[0]}
    out["E6_operating_points_seed0"] = op_table
    out["E7_selective_accuracy"] = {k: {pt: mean_std([r[pt] for r in v]) for pt in v[0]} for k, v in sel.items()}

    # ── E3 ablations ──────────────────────────────────────────────────────────
    log("E3 ablations")
    variants = {
        "answer-mean, layers %s (main)" % TL: ("resp_mean", TL, {}),
        "answer-last-token, layers %s" % TL: ("resp_last", TL, {}),
        "PRE-GENERATION (prompt last token), layers %s" % mc["pre_layers"]: ("prompt_last", mc["pre_layers"], {}),
        "last layer only [%d]" % L: ("resp_mean", [L], {}),
        "late layers [%d..%d]" % (L - 3, L): ("resp_mean", list(range(L - 3, L + 1)), {}),
        "single middle layer [%d]" % TL[0]: ("resp_mean", [TL[0]], {}),
        "every 4th layer": ("resp_mean", list(range(4, L + 1, 4)), {}),
        "+ SupCon loss (w=0.3)": ("resp_mean", TL, {"supcon_weight": 0.3}),
        "linear head (no hidden layers)": ("resp_mean", TL, {"hidden_dims": []}),
    }
    abl = {}
    for name, (pool, layers, kw) in variants.items():
        X = D.X(pool, layers)
        aucs, f1s = [], []
        for seed in abl_seeds:
            tr, va, te = D.split(seed, tc["val_frac"], tc["test_frac"])
            pr, _, _ = train_mlp(X[tr], D.y[tr], X[va], D.y[va], cfg, seed, device, **kw)
            calibrate(pr, X[va], D.y[va], device)
            pv, pt = mlp_scores(pr, X[va], device), mlp_scores(pr, X[te], device)
            aucs.append(detection_metrics(D.y[te], pt)["auroc"])
            f1s.append(gate_metrics(D.y[te], pt, choose_threshold(D.y[va], pv, tc["max_fir"]))["f1"])
        abl[name] = {"auroc": mean_std(aucs), "f1": mean_std(f1s), "dim": int(X.shape[1])}
        log(f"  {name:55s} AUROC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    out["E3_ablations"] = abl

    # ── E4 cross-dataset ──────────────────────────────────────────────────────
    log("E4 cross-dataset (leave-one-dataset-out)")
    cross = {}
    for held in sources:
        tr_idx = np.where(D.source != held)[0]
        te_idx = np.where(D.source == held)[0]
        aucs, aucs_in, ent = [], [], []
        for seed in abl_seeds:
            tr, va, _ = D.split(seed, tc["val_frac"], 0.15, subset=tr_idx)
            pr, _, _ = train_mlp(Xmain[tr], D.y[tr], Xmain[va], D.y[va], cfg, seed, device)
            aucs.append(detection_metrics(D.y[te_idx], mlp_scores(pr, Xmain[te_idx], device))["auroc"])
            # in-domain reference: same size train set that includes the held-out source
            tr2, va2, te2 = D.split(seed, tc["val_frac"], tc["test_frac"])
            m2 = D.source[te2] == held
            pr2, _, _ = train_mlp(Xmain[tr2], D.y[tr2], Xmain[va2], D.y[va2], cfg, seed, device)
            aucs_in.append(detection_metrics(D.y[te2][m2], mlp_scores(pr2, Xmain[te2][m2], device))["auroc"])
        cross[held] = {"trained_without_it": mean_std(aucs), "trained_with_it": mean_std(aucs_in),
                       "entropy_baseline": detection_metrics(D.y[te_idx], D.entropy_mean[te_idx])["auroc"]}
        log(f"  held-out {held:9s}: unseen {np.mean(aucs):.4f} | seen {np.mean(aucs_in):.4f} | "
            f"entropy {cross[held]['entropy_baseline']:.4f}")
    out["E4_cross_dataset"] = cross

    # ── E5 layer sweep ────────────────────────────────────────────────────────
    log("E5 layer sweep")
    tr, va, te = D.split(seeds[0], tc["val_frac"], tc["test_frac"])
    trv = np.concatenate([tr, va])
    sweep = []
    for l in range(L + 1):
        row = {"layer": l}
        for pool in ("resp_mean", "prompt_last"):
            X = D.X(pool, [l])
            row[pool] = detection_metrics(D.y[te], logreg(X[trv], D.y[trv]).predict_proba(X[te])[:, 1])["auroc"]
        sweep.append(row)
    out["E5_layer_sweep"] = sweep
    log("  best answer layer %d (%.4f), best pre-generation layer %d (%.4f)" % (
        max(sweep, key=lambda r: r["resp_mean"])["layer"], max(r["resp_mean"] for r in sweep),
        max(sweep, key=lambda r: r["prompt_last"])["layer"], max(r["prompt_last"] for r in sweep)))

    # ── deployed probes ───────────────────────────────────────────────────────
    log("Training deployed probes")
    ck = cfg["inference"]["checkpoint_dir"]
    tr, va, te = D.split(seeds[0], tc["val_frac"], tc["test_frac"])
    deployed = {}
    for kind, pool, layers, max_fir in (("answer", "resp_mean", TL, tc["max_fir"]),
                                         ("pre", "prompt_last", mc["pre_layers"], 0.02)):
        X = D.X(pool, layers)
        pr, vauc, _ = train_mlp(X[tr], D.y[tr], X[va], D.y[va], cfg, seeds[0], device)
        calibrate(pr, X[va], D.y[va], device)
        tau = choose_threshold(D.y[va], mlp_scores(pr, X[va], device), max_fir)
        pt = mlp_scores(pr, X[te], device)
        info = {"pooling": pool, "layers": layers, "threshold": tau, "max_fir": max_fir,
                "val_auroc": vauc, "test": detection_metrics(D.y[te], pt), "gate": gate_metrics(D.y[te], pt, tau),
                "feature_tokens": cfg["data"]["max_new_tokens"]}
        save_checkpoint(os.path.join(ck, "best_probe.pt" if kind == "answer" else "pre_probe.pt"), pr,
                        extra={"config": cfg, "probe_info": info})
        deployed[kind] = info
        log(f"  {kind}: test AUROC {info['test']['auroc']:.4f}, tau={tau:.3f}, FIR {info['gate']['fir']:.3f}")
    out["deployed"] = deployed

    with open(os.path.join(R, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ── figures ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    names = {"mlp": "MLP probe (ours)", "logreg": "Linear probe", "entropy_mean": "Entropy", "perplexity": "Perplexity"}
    for k, (fpr, tpr, _) in roc_data.items():
        ax[0, 0].plot(fpr, tpr, label=f"{names[k]} ({out['E1_E2_detection'][k]['auroc']['mean']:.3f})")
    ax[0, 0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0, 0].set(title="ROC (test, seed 0) — legend: mean AUROC over seeds", xlabel="FPR", ylabel="TPR")
    ax[0, 0].legend(fontsize=9)
    ls = [r["layer"] for r in sweep]
    ax[0, 1].plot(ls, [r["resp_mean"] for r in sweep], "o-", label="answer (mean-pooled)")
    ax[0, 1].plot(ls, [r["prompt_last"] for r in sweep], "s-", label="pre-generation (question only)")
    ax[0, 1].axhline(out["E1_E2_detection"]["entropy_mean"]["auroc"]["mean"], color="gray", ls="--", label="entropy")
    ax[0, 1].set(title="Linear probe AUROC by layer", xlabel="hidden_states index", ylabel="AUROC")
    ax[0, 1].legend(fontsize=9)
    cov = np.arange(1, len(sel_curves["mlp"]) + 1) / len(sel_curves["mlp"])
    for k, c in sel_curves.items():
        ax[0, 2].plot(cov, c, label=names.get(k, k))
    ax[0, 2].set(title="Selective answering (answer least-risky first)", xlabel="coverage", ylabel="accuracy of answered")
    ax[0, 2].legend(fontsize=9)
    for k, st in (("before", "o--"), ("after", "s-")):
        c, a, _ = rel[k]
        ax[1, 0].plot(c, a, st, label=f"{k} Platt scaling")
    ax[1, 0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[1, 0].set(title="Reliability diagram (risk vs observed hallucination rate)", xlabel="predicted risk",
                 ylabel="observed hallucination rate")
    ax[1, 0].legend(fontsize=9)
    th = [r["threshold"] for r in op_table if not r.get("deployed")]
    for k in ("precision", "recall", "f1", "fir", "intervened"):
        ax[1, 1].plot(th, [r[k] for r in op_table if not r.get("deployed")], "o-", label=k)
    ax[1, 1].axvline(deployed["answer"]["threshold"], color="k", ls=":", label="calibrated τ")
    ax[1, 1].set(title="Gate operating curve (test, seed 0)", xlabel="threshold τ")
    ax[1, 1].legend(fontsize=9)
    an = list(abl)
    ax[1, 2].barh(range(len(an)), [abl[n]["auroc"]["mean"] for n in an], xerr=[abl[n]["auroc"]["std"] for n in an])
    ax[1, 2].set_yticks(range(len(an)), [textwrap.fill(n, 34) for n in an], fontsize=7)
    ax[1, 2].set_xlim(0.5, 1.0)
    ax[1, 2].invert_yaxis()
    ax[1, 2].set(title="Ablations (AUROC, mean ± std)")
    plt.tight_layout()
    plt.savefig(os.path.join(R, "evaluation.png"), dpi=120)
    log(f"Done → {R}/metrics.json, {R}/evaluation.png")


if __name__ == "__main__":
    main()
