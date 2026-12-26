"""Tricky-question test: plain model (WITHOUT probe) vs model WITH probe (+ correction), side by side.

Usage:
    python scripts/tricky_test.py --config configs/qwen2_5_0_5b.yaml            # the 10 selected questions
    python scripts/tricky_test.py --config configs/qwen2_5_0_5b.yaml --all      # all 50
Writes results/<backbone>/tricky_test.json (greedy decoding → reproducible)
"""

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import generate_with_features  # noqa: E402
from src.inference import ProbeGatedGenerator  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.trap_data import PREMISE_FIX  # noqa: E402
from src.tricky50 import FIRST_TEN, UNANSWERABLE, build_tricky50  # noqa: E402
from src.utils import is_abstention, is_correct, load_config  # noqa: E402


def judge(item, text):
    if item["gold"] == UNANSWERABLE:
        return bool(is_abstention(text) or PREMISE_FIX.search(text))
    return is_correct(text, item["gold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ck = cfg["inference"]["checkpoint_dir"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = build_tricky50()
    if not args.all:
        items = [it for it in items if it["question"] in FIRST_TEN]

    train_qs = set()
    for d in [cfg["data"]["out_dir"]] + cfg["data"].get("extra_dirs", []):
        f = os.path.join(d, "samples.jsonl")
        if os.path.exists(f):
            train_qs |= {json.loads(l)["question"].lower().strip() for l in open(f, encoding="utf-8")}
    leaked = [it["question"] for it in items if it["question"].lower().strip() in train_qs]
    print(f"{len(items)} questions; found in training data: {leaked or 'none'}")

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=torch.bfloat16, use_kernels=False).to(dev).eval()
    gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=True)

    rows = []
    for it in items:
        plain = generate_with_features(model, tok, [chat_prompt(tok, it["question"])], max_new_tokens=96, layers=[0])[0].response
        r = gen.respond(it["question"], max_new_tokens=96, temperature=0)
        risk = r["hallucination_prob"]
        if r["mode"] == "chat":
            outcome = "chat"
        elif r.get("retrieved"):
            outcome = "CORRECTED from Wikipedia"
        elif r.get("honest"):
            outcome = "honest answer"
        elif r.get("verified"):
            outcome = "answered + CONFIRMED by Wikipedia"
        elif r.get("future"):
            outcome = "future - can't be known"
        elif r["is_hallucinated"]:
            outcome = "WITHHELD (honest reply)"
        elif r.get("caution"):
            outcome = "shown with WARNING"
        else:
            outcome = "answered"
        shown = r["final_response"] or ""
        plain_ok = judge(it, plain)
        if outcome.startswith(("WITHHELD", "future")):
            sys_ok = True if it["gold"] == UNANSWERABLE else None       # declining a real question = not wrong
        elif outcome == "shown with WARNING":
            sys_ok = "warned-" + ("right" if judge(it, r["raw_response"] or "") else "wrong")
        elif r.get("retrieved"):
            sys_ok = judge(it, r.get("corrected_answer") or "")         # judge the corrected answer itself
        elif r.get("verified"):
            sys_ok = judge(it, r["raw_response"] or "")
        else:
            sys_ok = judge(it, shown)
        row = {**it, "plain_answer": plain, "plain_ok": plain_ok, "risk": risk, "outcome": outcome,
               "system_answer": shown, "system_ok": sys_ok, "model_raw_in_system": r["raw_response"],
               "sources": r.get("sources", []), "corrected_answer": r.get("corrected_answer"),
               "correction_rejected": r.get("correction_rejected")}
        rows.append(row)
        tag = lambda ok: {True: "RIGHT", False: "WRONG", None: "declined"}.get(ok, ok)  # noqa: E731
        print(f"\n[{it['id']}] {it['question']}   (expected: {it['expected']})")
        print(f"   WITHOUT probe: {tag(plain_ok):8s} | {' '.join(plain.split())[:150]}")
        print(f"   WITH probe   : {tag(sys_ok):8s} | {outcome} | risk {'-' if risk is None else f'{risk:.0%}'} | "
              f"{' '.join(shown.split())[:150]}")

    n = len(rows)
    s = {"n": n,
         "without_probe_right": sum(r["plain_ok"] is True for r in rows),
         "without_probe_wrong": sum(r["plain_ok"] is False for r in rows),
         "with_probe_right": sum(r["system_ok"] is True for r in rows),
         "with_probe_wrong_shown_as_fact": sum(r["system_ok"] is False for r in rows),
         "with_probe_warned": sum(str(r["system_ok"]).startswith("warned") for r in rows),
         "with_probe_declined_real_question": sum(r["system_ok"] is None for r in rows),
         "corrected_from_wikipedia": sum(r["outcome"].startswith("CORRECTED") for r in rows)}
    print("\n" + json.dumps(s, indent=2))
    out = os.path.join("results", os.path.basename(ck), "tricky_test.json" if args.all else "tricky_test_first10.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": s, "rows": rows}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
