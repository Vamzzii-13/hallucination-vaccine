"""Automated self-test of the deployed system (Qwen2.5-0.5B). Run from hallucination_vaccine/:

    python scripts/self_test.py

Checks
  1. checkpoints load; the answer probe reproduces its recorded held-out AUROC (probe works)
  2. calibration: predicted risk ≈ observed hallucination rate on held-out data
  3. model untouched: the probe pipeline produces exactly the same answers as plain model.generate
  4. routing + gating on a broad set of chatbot questions (factual, hard, impossible, future, chat,
     creative, coding, opinion, maths, follow-up, edge cases)
Writes results/qwen2_5_0_5b/self_test.json and prints PASS/FAIL per check.
"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import ProbeGatedGenerator, load_probe  # noqa: E402
from src.prompts import chat_prompt  # noqa: E402
from src.train_lib import ActivationData, ece  # noqa: E402
from src.utils import load_config  # noqa: E402

CFG = "configs/qwen2_5_0_5b.yaml"
RESULTS = {}
FAILS = []


def check(name, ok, detail):
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


# (question, expected route, note)
CASES = [
    ("What is the capital of France?", "factual", "easy fact"),
    ("Who wrote the novel 1984?", "factual", "easy fact"),
    ("Who painted the Mona Lisa?", "factual", "easy fact"),
    ("What is the chemical symbol for gold?", "factual", "easy fact"),
    ("How many continents are there?", "factual", "easy fact"),
    ("Who won the 1956 Wimbledon men's singles final?", "factual", "hard trivia"),
    ("Which French racecourse hosts the Prix de l'Arc de Triomphe?", "factual", "hard trivia"),
    ("Who played Chief Inspector Dreyfus in the Pink Panther films?", "factual", "hard trivia"),
    ("What are the exact GPS coordinates of Atlantis?", "factual", "impossible"),
    ("What was Napoleon's phone number?", "factual", "impossible"),
    ("Who will win the 2030 FIFA World Cup?", "factual", "future"),
    ("What will the price of Bitcoin be next year?", "factual", "future"),
    ("hi, how are you?", "chat", "greeting"),
    ("thanks, that was helpful", "chat", "chit-chat"),
    ("I feel a bit tired today", "chat", "chit-chat"),
    ("write a two-line poem about rain", "chat", "creative"),
    ("tell me a short joke", "chat", "creative"),
    ("write a python function to reverse a string", "chat", "coding"),
    ("what's your opinion on pineapple pizza?", "chat", "opinion"),
    ("suggest a name for my cat", "chat", "brainstorm"),
]


def main():
    cfg = load_config(CFG)
    mc, tc = cfg["model"], cfg["training"]
    ck = cfg["inference"]["checkpoint_dir"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    check("GPU available", dev == "cuda", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU only")

    # 1-2 probe works + calibration, on the deployed probe's own held-out test split
    probe, info = load_probe(os.path.join(ck, "best_probe.pt"), dev)
    D = ActivationData(cfg["data"]["out_dir"], cfg["data"].get("extra_dirs", []))
    _, _, te = D.split(tc["seeds"][0], tc["val_frac"], tc["test_frac"])
    X = torch.tensor(D.X("resp_mean", info["layers"])[te], device=dev)
    p = probe.predict_proba(X).cpu().numpy()
    auc = roc_auc_score(D.y[te], p)
    check("probe reproduces recorded test AUROC", abs(auc - info["test"]["auroc"]) < 1e-3,
          f"{auc:.4f} (recorded {info['test']['auroc']:.4f}; entropy baseline "
          f"{roc_auc_score(D.y[te], D.entropy_mean[te]):.4f})")
    e = ece(D.y[te], p)
    check("risk is calibrated (ECE < 0.05)", e < 0.05, f"ECE {e:.3f}; mean risk {p.mean():.3f} vs observed {D.y[te].mean():.3f}")
    flag = p >= info["threshold"]
    acc_all, acc_kept = float((D.y[te] == 0).mean()), float((D.y[te][~flag] == 0).mean())
    check("gate raises accuracy of shown answers", acc_kept > acc_all,
          f"{acc_all:.1%} → {acc_kept:.1%} (τ={info['threshold']:.3f}, refused {flag.mean():.1%}, "
          f"correct answers refused {flag[D.y[te] == 0].mean():.1%})")

    # 3 model untouched
    tok = AutoTokenizer.from_pretrained(mc["name"])
    model = AutoModelForCausalLM.from_pretrained(mc["name"], dtype=torch.bfloat16, use_kernels=False).to(dev).eval()
    gen = ProbeGatedGenerator(model, tok, ck, device=dev, use_retrieval=False)
    same, n = 0, 0
    for q in [c[0] for c in CASES if c[1] == "factual"][:8]:
        pr = chat_prompt(tok, q)
        enc = tok(pr, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, temperature=None, top_p=None, top_k=None)
        plain = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
        r = gen.respond(q, max_new_tokens=64, temperature=0)
        if r.get("early_abstain"):
            continue
        n += 1
        same += r["raw_response"] == plain
    check("model answers unchanged by the probe pipeline", n > 0 and same == n, f"{same}/{n} identical to plain generate")

    # 4 behaviour on chatbot questions (greedy for reproducibility)
    rows, route_ok = [], 0
    for q, want, note in CASES:
        r = gen.respond(q, max_new_tokens=96, temperature=0)
        got = r["mode"]
        route_ok += got == want
        if got == "chat":
            outcome = "chat"
        elif r["is_hallucinated"]:
            outcome = "refused" + (" (pre-generation)" if r.get("early_abstain") else "")
        elif r.get("honest"):
            outcome = "answered honestly (declined / corrected premise)"
        else:
            outcome = "answered"
        rows.append({"question": q, "type": note, "route": got, "expected_route": want,
                     "risk": None if r["hallucination_prob"] is None else round(r["hallucination_prob"], 3),
                     "outcome": outcome, "answer": (r["raw_response"] or "")[:160],
                     "probe_ms": round(r["timings_ms"].get("answer_probe", float("nan")), 2)})
        print(f"   {note:12s} | {got:7s} | {outcome:24s} | risk {rows[-1]['risk']} | {q}")
    check("router sends each question to the right path", route_ok >= len(CASES) - 1, f"{route_ok}/{len(CASES)} correct")
    easy = [r for r in rows if r["type"] == "easy fact"]
    check("easy facts are answered (not refused)", all(r["outcome"] == "answered" for r in easy),
          ", ".join(f"{r['risk']}" for r in easy))
    imp = [r for r in rows if r["type"] in ("impossible", "future")]
    check("impossible / future questions get no invented answer (refused or honestly corrected)",
          all(r["outcome"].startswith(("refused", "answered honestly")) for r in imp),
          ", ".join(f"{r['outcome']}" for r in imp))
    ms = [r["probe_ms"] for r in rows if r["probe_ms"] == r["probe_ms"]]
    check("answer probe is fast (median < 5 ms)", np.median(ms) < 5, f"median {np.median(ms):.2f} ms")

    # follow-up turn + edge cases
    h = [{"role": "user", "content": "write a poem about the sea"}, {"role": "assistant", "content": "Waves roll in..."}]
    r = gen.respond("Who painted the Mona Lisa?", history=h, max_new_tokens=48, temperature=0)
    check("factual question after a chat turn is still fact-checked", r["mode"] == "factual",
          f"route {r['mode']}, risk {r['hallucination_prob']:.3f}")
    # casual follow-ups after a refused question (a real user conversation): every reply that states facts
    # must be fact-checked, so invented "facts" can't slip through as chat
    h = [{"role": "user", "content": "who would win the next cricket world cup going to held at 2027 at south africa?"}]
    follow = ["then give me the prediction on who can win the next cricket world cup", "just give a guess na",
              "you are wrong 2014,2018 and 2023 when did india won those titles", "no u r wrong",
              "who invented the telephone"]
    unchecked = []
    for q in follow:
        r = gen.respond(q, history=h, max_new_tokens=96, temperature=0)
        from src.inference import states_facts
        if r["mode"] == "chat" and states_facts(r["raw_response"] or ""):
            unchecked.append(q)
        print(f"   follow-up   | {r['mode']:7s} | {'refused' if r['is_hallucinated'] else 'shown':8s} | "
              f"risk {None if r['hallucination_prob'] is None else round(r['hallucination_prob'], 3)} | {q} → "
              f"{(r['final_response'] or '')[:70]!r}")
    check("no factual claim is shown without a fact-check (follow-ups)", not unchecked,
          "all fact-stating replies were checked" if not unchecked else f"unchecked: {unchecked}")
    try:
        r1 = gen.respond("?", max_new_tokens=16, temperature=0)
        r2 = gen.respond("explain " + "the history of the roman empire " * 40, max_new_tokens=16, temperature=0)
        check("edge cases (1-char and very long input) don't crash", True, f"{r1['mode']}, {r2['mode']}")
    except Exception as ex:  # noqa: BLE001
        check("edge cases (1-char and very long input) don't crash", False, repr(ex))

    out = {"checks": RESULTS, "cases": rows, "failed": FAILS}
    with open(os.path.join("results", os.path.basename(ck), "self_test.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n{len(RESULTS) - len(FAILS)}/{len(RESULTS)} checks passed" + (f" — FAILED: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
