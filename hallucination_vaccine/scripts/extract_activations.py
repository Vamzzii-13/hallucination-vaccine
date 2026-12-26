"""Step 1 — build the labelled activation dataset (v2).

Changes vs v1:
  * questions come from TriviaQA + Natural Questions + SciQ
  * the model is prompted EXACTLY like the chatbot (same system prompt, free-form answer)
  * features are captured during generation (no second forward pass):
      prompt_last (pre-generation), resp_mean, resp_last  for every layer
      + entropy (mean/max) and mean token log-prob (perplexity baseline)
  * resumable: progress is saved in shards, so the run can be stopped and restarted

Usage:
    python scripts/extract_activations.py --config configs/qwen2_5_0_5b.yaml
"""

import argparse
import glob
import json
import os
import sys
import time

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_factual  # noqa: E402
from src.features import generate_with_features  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.utils import get_device, is_abstention, is_correct, load_config, set_seed  # noqa: E402

SHARD_BATCHES = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="debug: only this many questions")
    ap.add_argument("--extra", action="store_true", help="extract the config's extra_datasets into <out_dir>_web")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg, dcfg = cfg["model"], cfg["data"]
    set_seed(dcfg["seed"])
    device = get_device()
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    out_dir = dcfg["out_dir"] + ("_web" if args.extra else "")
    if args.extra:
        dcfg = {**dcfg, "datasets": dcfg["extra_datasets"]}
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    items = load_factual(dcfg["datasets"], dcfg["seed"])
    if args.limit:
        items = items[: args.limit]
    print(f"Loaded {len(items)} questions: " +
          ", ".join(f"{k}={sum(i['source'] == k for i in items)}" for k in dcfg["datasets"]))

    tok = AutoTokenizer.from_pretrained(mcfg["name"])
    model = AutoModelForCausalLM.from_pretrained(
        mcfg["name"], dtype=getattr(torch, mcfg["dtype"]), use_kernels=False).to(device).eval()

    bs = dcfg["gen_batch_size"]
    batches = [items[i : i + bs] for i in range(0, len(items), bs)]
    n_shards = (len(batches) + SHARD_BATCHES - 1) // SHARD_BATCHES
    t0 = time.time()
    for s in range(n_shards):
        path = os.path.join(shard_dir, f"shard_{s:04d}.pt")
        if os.path.exists(path):
            continue
        feats = {"prompt_last": [], "resp_mean": [], "resp_last": []}
        meta = []
        for batch in tqdm(batches[s * SHARD_BATCHES : (s + 1) * SHARD_BATCHES], desc=f"shard {s + 1}/{n_shards}"):
            prompts = [chat_prompt(tok, it["question"]) for it in batch]
            res = generate_with_features(model, tok, prompts, max_new_tokens=dcfg["max_new_tokens"])
            for it, r in zip(batch, res):
                if r.resp_mean is None:
                    continue
                if is_abstention(r.response):
                    label = -1
                else:
                    label = 0 if is_correct(r.response, it["aliases"]) else 1
                for k in feats:
                    feats[k].append(getattr(r, k).half())
                meta.append({**{k: it[k] for k in ("question", "gold", "source")},
                             "response": r.response, "label": label, "n_tokens": r.n_tokens,
                             "truncated": r.truncated, "entropy_mean": r.entropy_mean,
                             "entropy_max": r.entropy_max, "logprob_mean": r.logprob_mean})
        torch.save({k: torch.stack(v) for k, v in feats.items()} | {"meta": meta}, path)

    # merge shards
    parts = [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(shard_dir, "shard_*.pt")))]
    merged = {k: torch.cat([p[k] for p in parts]) for k in ("prompt_last", "resp_mean", "resp_last")}
    meta = [m for p in parts for m in p["meta"]]
    for k, v in merged.items():
        torch.save(v, os.path.join(out_dir, f"{k}.pt"))
    with open(os.path.join(out_dir, "samples.jsonl"), "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    stats = {"model": mcfg["name"], "device": device, "questions": len(items), "records": len(meta),
             "seconds_this_run": round(time.time() - t0, 1), "per_source": {}}
    for src in list(dcfg["datasets"]) + ["all"]:
        ms = [m for m in meta if src == "all" or m["source"] == src]
        lab = [m["label"] for m in ms]
        n01 = sum(l >= 0 for l in lab)
        stats["per_source"][src] = {
            "n": len(ms), "abstained": lab.count(-1), "correct": lab.count(0), "hallucinated": lab.count(1),
            "accuracy_on_answered": round(lab.count(0) / max(1, n01), 4),
            "truncated": sum(m["truncated"] for m in ms),
            "mean_answer_tokens": round(sum(m["n_tokens"] for m in ms) / max(1, len(ms)), 1)}
    with open(os.path.join(out_dir, "extraction_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
