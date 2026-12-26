"""Train the question-type router: a linear probe on the last prompt token that predicts whether
a prompt is a factual question (→ fact-check with the hallucination probe) or something else
(chit-chat, creative writing, coding, opinions → answer normally, no fact-check).

Usage:
    python scripts/train_router.py --config configs/qwen2_5_0_5b.yaml
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.probe import LinearProbe  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.router_data import (TEST_CONVERSATIONAL_FACTUAL, TEST_CONVERSATIONAL_OTHER, TEST_FACTUAL, TEST_FUTURE,
                             TEST_OTHER, build_router_set)  # noqa: E402
from src.utils import get_device, load_config, set_seed  # noqa: E402


@torch.no_grad()
def prompt_features(model, tok, prompts, layer, bs=32):
    """Hidden state of `layer` at the last prompt token (same quantity the chatbot sees at step 0)."""
    tok.padding_side = "left"
    feats = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat_prompt(tok, p) for p in prompts[i : i + bs]], return_tensors="pt", padding=True).to(model.device)
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp_min(0)
        out = model(**enc, position_ids=pos, output_hidden_states=True, logits_to_keep=1)   # no full-vocab logits
        feats.append(out.hidden_states[layer][:, -1, :].float().cpu())
    return torch.cat(feats)


def train_linear(Xtr, ytr, Xva, yva, epochs=300, wd=1e-2, lr=1e-2, device="cuda"):
    p = LinearProbe(Xtr.shape[1]).to(device)
    p.feat_mean.copy_(Xtr.mean(0))
    p.feat_std.copy_(Xtr.std(0).clamp_min(1e-6))
    opt = torch.optim.AdamW(p.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), device=device)
    best, state = -1, None
    for _ in range(epochs):
        p.train()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(p(Xtr), ytr, pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        auc = roc_auc_score(yva.cpu(), p.predict_proba(Xva).cpu())
        if auc > best:
            best, state = auc, {k: v.clone() for k, v in p.state_dict().items()}
    p.load_state_dict(state)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    mcfg = cfg["model"]
    set_seed(42)
    device = get_device()
    layer = mcfg["router_layer"]
    out_dir = cfg["inference"]["checkpoint_dir"]
    res_dir = os.path.join("results", os.path.basename(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    factual_qs = [json.loads(l)["question"] for l in open(os.path.join(cfg["data"]["out_dir"], "samples.jsonl"), encoding="utf-8")]
    prompts, labels = build_router_set(factual_qs)
    print(f"Router set: {len(prompts)} prompts ({sum(labels)} factual / {len(labels) - sum(labels)} other)")

    tok = AutoTokenizer.from_pretrained(mcfg["name"])
    model = AutoModelForCausalLM.from_pretrained(mcfg["name"], dtype=getattr(torch, mcfg["dtype"]),
                                                 use_kernels=False).to(device).eval()
    X = prompt_features(model, tok, prompts, layer)
    y = torch.tensor(labels, dtype=torch.float32)
    Xh = prompt_features(model, tok, TEST_FACTUAL + TEST_OTHER, layer)
    yh = np.array([1] * len(TEST_FACTUAL) + [0] * len(TEST_OTHER))
    Xf = prompt_features(model, tok, TEST_FUTURE, layer)
    Xc = prompt_features(model, tok, TEST_CONVERSATIONAL_FACTUAL + TEST_CONVERSATIONAL_OTHER, layer)
    yc = np.array([1] * len(TEST_CONVERSATIONAL_FACTUAL) + [0] * len(TEST_CONVERSATIONAL_OTHER))

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=labels, random_state=42)
    tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr].numpy(), random_state=42)
    d = lambda a: a.to(device)  # noqa: E731
    probe = train_linear(d(X[tr]), d(y[tr]), d(X[va]), d(y[va]), device=device)

    p_te = probe.predict_proba(d(X[te])).cpu().numpy()
    p_h = probe.predict_proba(d(Xh)).cpu().numpy()
    metrics = {
        "layer": layer, "n_prompts": len(prompts),
        "test_split": {"auroc": roc_auc_score(y[te], p_te), "accuracy": accuracy_score(y[te], p_te >= 0.5),
                       "f1": f1_score(y[te], p_te >= 0.5)},
        "handwritten_heldout": {"auroc": roc_auc_score(yh, p_h), "accuracy": accuracy_score(yh, p_h >= 0.5),
                                "n": len(yh)},
        "heldout_predictions_routed_to_factcheck": float((probe.predict_proba(d(Xf)).cpu().numpy() >= 0.5).mean()),
        "heldout_conversational_accuracy": float(((probe.predict_proba(d(Xc)).cpu().numpy() >= 0.5) == yc).mean()),
        "heldout_conversational_errors": [{"prompt": q, "true": "factual" if t else "other", "p_factual": round(float(v), 3)}
                                          for q, t, v in zip(TEST_CONVERSATIONAL_FACTUAL + TEST_CONVERSATIONAL_OTHER, yc,
                                                             probe.predict_proba(d(Xc)).cpu().numpy()) if (v >= 0.5) != t],
        "handwritten_errors": [{"prompt": p, "true": "factual" if t else "other", "p_factual": round(float(s), 3)}
                               for p, t, s in zip(TEST_FACTUAL + TEST_OTHER, yh, p_h) if (s >= 0.5) != t],
    }
    torch.save({"model_state_dict": probe.state_dict(), "layer": layer, "input_dim": X.shape[1],
                "metrics": metrics}, os.path.join(out_dir, "router_probe.pt"))
    with open(os.path.join(res_dir, "router_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
