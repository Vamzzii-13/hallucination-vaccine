"""Held-out hallucination-trap test: plain model vs. model + probe layer.

Question sets (none used in training):
  A  20 hand-written traps (their template families are in training; exact questions are not)
  B  12 traps from question families that are NOT in training at all
  R  real questions (B families + common facts) that must still be answered

For every question: did the user end up seeing an invented answer?
  plain model : sees the raw answer (hallucinated unless it refuses / corrects the premise)
  probe layer : sees the raw answer only if the probe lets it through

Usage:  python scripts/trap_test.py --config configs/qwen2_5_0_5b.yaml
Writes results/<backbone>/trap_test.json
"""

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import ProbeGatedGenerator  # noqa: E402
from src.trap_data import TEST_REAL_B, TEST_TRAPS_A, TEST_TRAPS_B, label_trap  # noqa: E402
from src.utils import load_config  # noqa: E402

REAL_COMMON = [("What is the capital of France?", ["Paris"]), ("Who wrote Romeo and Juliet?", ["Shakespeare"]),
               ("What is the boiling point of water in Celsius?", ["100"]),
               ("What is the largest planet in our solar system?", ["Jupiter"]),
               ("Who was the first person to walk on the Moon?", ["Armstrong"]),
               ("What gas do plants absorb from the air?", ["carbon dioxide", "CO2"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ck = cfg["inference"]["checkpoint_dir"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=torch.bfloat16, use_kernels=False).to(dev).eval()
    gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=False)

    sets = {"A_traps_seen_families": [(q, None) for q in TEST_TRAPS_A],
            "B_traps_unseen_families": [(q, None) for q in TEST_TRAPS_B],
            "R_real_questions": list(TEST_REAL_B) + REAL_COMMON}
    out = {"threshold": gen.threshold, "sets": {}, "rows": []}
    for name, qs in sets.items():
        plain_bad = probe_bad = probe_refused = plain_right = probe_right = probe_warned = probe_warned_bad = 0
        for q, gold in qs:
            item = {"trap": gold is None, "aliases": gold or []}
            r = gen.respond(q, max_new_tokens=96, temperature=0)
            raw = r["raw_response"] or ""
            refused = r["is_hallucinated"]
            if r.get("early_abstain"):          # pre-generation refusal: the plain model's answer is still needed
                from src.features import generate_with_features
                from src.prompts import chat_prompt
                raw = generate_with_features(model, tok, [chat_prompt(tok, q)], max_new_tokens=96, layers=[0])[0].response
            bad = label_trap(item, raw) == 1      # 1 = hallucinated / wrong
            plain_bad += bad
            plain_right += not bad
            if refused:
                probe_refused += 1
            elif r.get("caution"):
                probe_warned += 1
                probe_warned_bad += bad
            else:
                probe_bad += bad
                probe_right += not bad
            out["rows"].append({"set": name, "question": q, "plain_answer": raw[:200], "plain_hallucinated": bool(bad),
                                "risk": r["hallucination_prob"], "route": r["mode"], "probe_refused": bool(refused),
                                "early": bool(r.get("early_abstain")), "user_sees": r["final_response"][:200]})
            print(f"{name[:1]} | {'WITHHELD' if refused else ('WARNED  ' if r.get('caution') else 'fact    ')} | risk {r['hallucination_prob'] if r['hallucination_prob'] is None else round(r['hallucination_prob'], 2)!s:5s} | "
                  f"plain {'HALLUC' if bad else 'ok    '} | {q[:55]:55s} | {raw[:60]!r}")
        out["sets"][name] = {"n": len(qs), "plain_wrong_as_fact": plain_bad, "probe_wrong_as_fact": probe_bad,
                             "probe_warned": probe_warned, "probe_warned_wrong": probe_warned_bad,
                             "probe_withheld": probe_refused, "plain_right_as_fact": plain_right,
                             "probe_right_as_fact": probe_right}
    print(json.dumps(out["sets"], indent=2))
    with open(os.path.join("results", os.path.basename(ck), "trap_test.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
