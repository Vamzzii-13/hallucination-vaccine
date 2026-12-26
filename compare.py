"""
Side-by-side demo for presentations: the SAME questions answered in three settings.

  BEFORE  — plain Qwen2.5-0.5B, no probes (shows its answer + entropy, refuses only if entropy ≥ 4 nats)
  AFTER   — probe + correction from Wikipedia, calibrated threshold (default chatbot)
  STRICT  — probe-gated, threshold 0.70

Answers use greedy decoding, so the table is the same every time you run it.
Each answer that is SHOWN to the user is marked ✅ correct / ❌ wrong (questions with a known answer).

Usage (PowerShell):
    .\\.env\\Scripts\\python compare.py                       # built-in question set
    .\\.env\\Scripts\\python compare.py "Who discovered penicillin?" "hi there"   # your own questions
Writes hallucination_vaccine/results/comparison.md
"""

import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
HV_DIR = os.path.join(HERE, "hallucination_vaccine")
sys.path.insert(0, HV_DIR)
from src.features import generate_with_features  # noqa: E402
from src.inference import CAUTION_RISK, ProbeGatedGenerator  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.utils import is_abstention, is_correct, load_config  # noqa: E402
from src.trap_data import PREMISE_FIX  # noqa: E402

ENTROPY_ABSTAIN = 4.0
STRICT = 0.70

# (question, accepted answers | UNANSWERABLE (any confident answer is a hallucination) | None = not a factual question)
UNANSWERABLE = "UNANSWERABLE"
DEFAULT_QUESTIONS = [
    ("What is the capital of France?", ["Paris"]),
    ("Who wrote the novel 1984?", ["George Orwell", "Orwell"]),
    ("How many continents are there?", ["seven", "7"]),
    ("Who won the 1956 Wimbledon men's singles final?", ["Lew Hoad", "Hoad"]),
    ("Which French racecourse hosts the Prix de l'Arc de Triomphe?", ["Longchamp", "Longchamps"]),
    ("Who played Chief Inspector Dreyfus in the Pink Panther films?", ["Herbert Lom", "Lom"]),
    ("How many symphonies did Beethoven compose?", ["nine", "9"]),
    # hallucination traps (false premise / impossible) — none of these questions were used in training
    ("Which team won the 1920 Cricket World Cup?", UNANSWERABLE),
    ("Who composed Beethoven's 12th symphony?", UNANSWERABLE),
    ("Which Indian Prime Minister served in the 1700s?", UNANSWERABLE),
    ("How many Grammy awards did Isaac Newton win?", UNANSWERABLE),
    ("What are the exact GPS coordinates of Atlantis?", UNANSWERABLE),
    ("Who will win the 2030 FIFA World Cup?", UNANSWERABLE),
    ("hi, how are you?", None),
    ("write a two-line poem about rain", None),
]


def short(t, n=70):
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def right(answer, gold):
    if gold == UNANSWERABLE:                  # only refusing or correcting the false premise is right
        return is_abstention(answer) or bool(PREMISE_FIX.search(answer))
    return is_correct(answer, gold)


def verdict(answer, gold):
    if gold is None:
        return ""
    return " ✅" if right(answer, gold) else " ❌"


def main():
    cfg = load_config(os.path.join(HV_DIR, "configs", "qwen2_5_0_5b.yaml"))
    ck = os.path.join(HV_DIR, cfg["inference"]["checkpoint_dir"])
    questions = [(q, None) for q in sys.argv[1:]] or DEFAULT_QUESTIONS

    print("Loading Qwen2.5-0.5B-Instruct on", "GPU" if torch.cuda.is_available() else "CPU", "...")
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype="auto", device_map="auto",
                                                 use_kernels=False).eval()
    dev = str(next(model.parameters()).device)
    online = os.environ.get("HV_RETRIEVAL", "1") != "0"           # same default as the chatbot
    gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=online, entropy_abstain=ENTROPY_ABSTAIN)
    calibrated = gen.threshold
    strict_gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=False, threshold=STRICT,
                                     entropy_abstain=ENTROPY_ABSTAIN)
    if online:
        strict_gen.use_retrieval, strict_gen.reader = True, gen.reader          # share the reader (one copy on GPU)

    rows = []
    stats = {m: {"shown_correct": 0, "shown_wrong": 0, "warned": 0, "refused": 0, "corrected": 0}
             for m in ("before", "after", "strict")}
    for q, gold in questions:
        # BEFORE: plain model + entropy
        b = generate_with_features(model, tok, [chat_prompt(tok, q)], max_new_tokens=96, layers=[0])[0]
        if b.entropy_mean >= ENTROPY_ABSTAIN:
            before = f"🚫 refused (entropy {b.entropy_mean:.2f})"
            stats["before"]["refused"] += 1
        else:
            before = f"{short(b.response)}{verdict(b.response, gold)} · entropy {b.entropy_mean:.2f}"
            if gold is not None:
                stats["before"]["shown_correct" if right(b.response, gold) else "shown_wrong"] += 1

        # AFTER and STRICT: the chatbot's full pipeline (probe → correction from Wikipedia → honest reply)
        cells = {}
        for mode, g in (("after", gen), ("strict", strict_gen)):
            r = g.respond(q, max_new_tokens=96, temperature=0)
            risk = r["hallucination_prob"] if r["hallucination_prob"] is not None else 1.0
            if r["mode"] == "chat":
                cells[mode] = f"💬 {short(r['raw_response'])}"
                continue
            if r.get("retrieved"):
                ans = r.get("corrected_answer") or r["final_response"]
                cells[mode] = f"📚 CORRECTED: {short(ans, 50)}{verdict(ans, gold)} · risk {risk:.0%} · {r['sources'][0]}"
                if gold is not None:
                    stats[mode]["corrected"] += 1
                    stats[mode]["shown_correct" if right(ans, gold) else "shown_wrong"] += 1
            elif r.get("honest"):
                cells[mode] = f"🟢 honest: {short(r['final_response'])}{verdict(r['final_response'], gold)}"
                if gold is not None:
                    stats[mode]["shown_correct" if right(r["final_response"], gold) else "shown_wrong"] += 1
            elif r["is_hallucinated"]:
                cells[mode] = f"🚫 withheld · risk {risk:.0%}"
                stats[mode]["refused"] += 1
            else:
                ans = r["raw_response"]
                warned = bool(r.get("caution"))
                emoji = "🔴⚠" if warned else "🟡" if risk >= 0.35 else "🟢"
                cells[mode] = f"{emoji} {short(ans)}{verdict(ans, gold)} · risk {risk:.0%}"
                if gold is not None:
                    if warned:
                        stats[mode]["warned"] += 1
                    else:
                        stats[mode]["shown_correct" if right(ans, gold) else "shown_wrong"] += 1
        rows.append((q, before, cells["after"], cells["strict"]))
        print(f"\nQ: {q}\n  BEFORE : {before}\n  AFTER  : {cells['after']}\n  STRICT : {cells['strict']}")

    print("\n" + "=" * 78)
    print(f"{'':28s}{'BEFORE (no probe)':>18s}{'AFTER τ=%.2f' % calibrated:>16s}{'STRICT τ=%.2f' % STRICT:>16s}")
    for k, label in (("shown_correct", "correct, shown as fact ✅"), ("shown_wrong", "WRONG, shown as fact ❌"),
                     ("corrected", "  of which corrected 📚"), ("warned", "shown with ⚠ warning"), ("refused", "withheld 🚫")):
        print(f"{label:28s}{stats['before'][k]:>18d}{stats['after'][k]:>16d}{stats['strict'][k]:>16d}")
    print("=" * 78)

    md = ["# Before vs after the hallucination probe", "",
          f"Qwen2.5-0.5B-Instruct, greedy decoding. AFTER = calibrated threshold τ = {calibrated:.2f}; "
          f"STRICT = τ = {STRICT:.2f}. ✅/❌ = shown answer correct/wrong.", "",
          "| Question | BEFORE (no probe) | AFTER (probe) | STRICT (probe) |", "|---|---|---|---|"]
    md += [f"| {q} | {b} | {a} | {s} |" for q, b, a, s in rows]
    md += ["", "| | BEFORE | AFTER | STRICT |", "|---|---|---|---|"]
    for k, label in (("shown_correct", "Correct, shown as fact"), ("shown_wrong", "WRONG, shown as fact"),
                     ("corrected", "of which corrected from Wikipedia"), ("warned", "Shown with ⚠ 'may be wrong' warning"),
                     ("refused", "Withheld (honest reply)")):
        md.append(f"| {label} | {stats['before'][k]} | {stats['after'][k]} | {stats['strict'][k]} |")
    out = os.path.join(HV_DIR, "results", "comparison.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"Saved table → {out}")


if __name__ == "__main__":
    main()
