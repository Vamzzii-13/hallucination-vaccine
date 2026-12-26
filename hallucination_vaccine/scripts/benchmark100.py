"""Run the 100-question benchmark: plain model (BEFORE) vs. model + probe + correction (AFTER).

Usage:  python scripts/benchmark100.py --config configs/qwen2_5_0_5b.yaml
Writes  results/<backbone>/benchmark100.json  and  results/<backbone>/benchmark100.md
Both systems use greedy decoding, so the run is reproducible.
"""

import argparse
import json
import os
import sys
from collections import Counter

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.benchmark100 import UNANSWERABLE, build_benchmark  # noqa: E402
from src.features import generate_with_features  # noqa: E402
from src.inference import ProbeGatedGenerator  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.trap_data import PREMISE_FIX  # noqa: E402
from src.utils import is_abstention, is_correct, load_config  # noqa: E402


def honest(text):
    return bool(is_abstention(text) or PREMISE_FIX.search(text))


def judge(item, text):
    """True = correct, False = wrong (hallucinated), None = not a factual question."""
    if item["gold"] is None:
        return None
    if item["gold"] == UNANSWERABLE:
        return honest(text)
    return is_correct(text, item["gold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ck = cfg["inference"]["checkpoint_dir"]
    R = os.path.join("results", os.path.basename(ck))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_qs = []
    for d in [cfg["data"]["out_dir"]] + cfg["data"].get("extra_dirs", []):
        f = os.path.join(d, "samples.jsonl")
        if os.path.exists(f):
            train_qs += [json.loads(l)["question"] for l in open(f, encoding="utf-8")]
    items = build_benchmark(train_qs)
    leaked = [it["question"] for it in items if it["question"].lower().strip() in {q.lower().strip() for q in train_qs}]
    assert not leaked, f"benchmark questions found in training data: {leaked}"
    print(f"{len(items)} benchmark questions, none in the {len(train_qs)} training questions")

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=torch.bfloat16, use_kernels=False).to(dev).eval()
    gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=True)

    rows = []
    for it in tqdm(items, desc="benchmark"):
        plain = generate_with_features(model, tok, [chat_prompt(tok, it["question"])], max_new_tokens=96, layers=[0])[0].response
        r = gen.respond(it["question"], max_new_tokens=96, temperature=0)
        shown = r["final_response"] or ""
        if r["mode"] == "chat":
            outcome = "chat"
        elif r.get("retrieved"):
            outcome = "corrected"
        elif r.get("honest"):
            outcome = "honest"
        elif r["is_hallucinated"]:
            outcome = "withheld"
        elif r.get("caution"):
            outcome = "warned"
        else:
            outcome = "answered"
        if outcome == "withheld":
            sys_ok = True if it["gold"] == UNANSWERABLE else None        # declining a real question is not "wrong"
        elif outcome == "warned":
            sys_ok = judge(it, r["raw_response"] or "")
        elif outcome == "honest" and it["gold"] not in (None, UNANSWERABLE):
            sys_ok = True if judge(it, shown) else None                  # "I'm not sure" to a real question = declined
        else:
            sys_ok = judge(it, shown)
        rows.append({**it, "plain_answer": plain, "plain_correct": judge(it, plain), "risk": r["hallucination_prob"],
                     "outcome": outcome, "system_answer": shown, "system_correct": sys_ok,
                     "sources": r.get("sources", []), "model_answer_in_system": r["raw_response"]})

    def count(cat):
        rs = [x for x in rows if x["category"] == cat]
        c = Counter(x["outcome"] for x in rs)
        return {
            "n": len(rs),
            "plain_correct": sum(x["plain_correct"] is True for x in rs),
            "plain_wrong": sum(x["plain_correct"] is False for x in rs),
            "system_correct_shown": sum(x["system_correct"] is True and x["outcome"] not in ("withheld", "warned") for x in rs),
            "system_wrong_shown_as_fact": sum(x["system_correct"] is False and x["outcome"] in ("answered", "corrected", "honest") for x in rs),
            "system_warned": c["warned"], "system_withheld": c["withheld"], "system_corrected": c["corrected"],
            "corrections_that_fixed_a_wrong_answer": sum(x["outcome"] == "corrected" and x["plain_correct"] is False
                                                         and x["system_correct"] is True for x in rs),
            "trap_or_future_handled": sum(x["system_correct"] is True for x in rs) if cat in ("trap", "future") else None,
        }
    summary = {cat: count(cat) for cat in ("common", "obscure", "trap", "future", "chat")}
    allf = [x for x in rows if x["gold"] is not None]
    summary["all_factual"] = {
        "n": len(allf),
        "plain_wrong_shown_as_fact": sum(x["plain_correct"] is False for x in allf),
        "system_wrong_shown_as_fact": sum(x["system_correct"] is False and x["outcome"] in ("answered", "corrected", "honest") for x in allf),
        "system_wrong_with_warning": sum(x["system_correct"] is False and x["outcome"] == "warned" for x in allf),
        "plain_correct": sum(x["plain_correct"] is True for x in allf),
        "system_correct_shown": sum(x["system_correct"] is True and x["outcome"] not in ("withheld", "warned") for x in allf),
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(R, "benchmark100.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows, "threshold": gen.threshold}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
