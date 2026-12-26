"""Step 1b — answer the hallucination-trap questions and record activations (same format as step 1).

Usage:
    python scripts/extract_traps.py --config configs/qwen2_5_0_5b.yaml
Output: data/<backbone>_traps/{prompt_last,resp_mean,resp_last}.pt, samples.jsonl, extraction_stats.json
"""

import argparse
import json
import os
import sys
import time

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import generate_with_features  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.trap_data import build_traps, label_trap  # noqa: E402
from src.utils import get_device, load_config, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    mc, dc = cfg["model"], cfg["data"]
    set_seed(dc["seed"])
    dev = get_device()
    out_dir = dc["out_dir"] + "_traps"
    os.makedirs(out_dir, exist_ok=True)
    items = build_traps(dc["seed"])
    print(f"{len(items)} trap-set questions on {dev}")

    tok = AutoTokenizer.from_pretrained(mc["name"])
    model = AutoModelForCausalLM.from_pretrained(mc["name"], dtype=getattr(torch, mc["dtype"]),
                                                 use_kernels=False).to(dev).eval()
    feats = {"prompt_last": [], "resp_mean": [], "resp_last": []}
    meta = []
    t0 = time.time()
    bs = dc["gen_batch_size"]
    for i in tqdm(range(0, len(items), bs), desc="traps"):
        batch = items[i : i + bs]
        res = generate_with_features(model, tok, [chat_prompt(tok, it["question"]) for it in batch],
                                     max_new_tokens=dc["max_new_tokens"])
        for it, r in zip(batch, res):
            if r.resp_mean is None:
                continue
            for k in feats:
                feats[k].append(getattr(r, k).half())
            meta.append({"question": it["question"], "gold": it["gold"], "aliases": it["aliases"],
                         "source": it["source"], "trap": it["trap"], "family": it["family"],
                         "response": r.response, "label": label_trap(it, r.response), "n_tokens": r.n_tokens,
                         "truncated": r.truncated, "entropy_mean": r.entropy_mean, "entropy_max": r.entropy_max,
                         "logprob_mean": r.logprob_mean})
    for k, v in feats.items():
        torch.save(torch.stack(v), os.path.join(out_dir, f"{k}.pt"))
    with open(os.path.join(out_dir, "samples.jsonl"), "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    tr = [m for m in meta if m["trap"]]
    rl = [m for m in meta if not m["trap"]]
    stats = {"n": len(meta), "seconds": round(time.time() - t0, 1),
             "trap_questions": len(tr), "trap_hallucinated": sum(m["label"] for m in tr),
             "trap_hallucination_rate": round(sum(m["label"] for m in tr) / max(1, len(tr)), 3),
             "real_questions": len(rl), "real_correct": sum(1 - m["label"] for m in rl)}
    with open(os.path.join(out_dir, "extraction_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
