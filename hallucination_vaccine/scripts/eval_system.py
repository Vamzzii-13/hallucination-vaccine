"""Step 4 — end-to-end system evaluation on held-out test questions.

Compares three systems on the same random sample of test questions:
  A. plain LLM            — always answers (closed-book)
  B. probe + abstain      — refuses when risk ≥ τ
  C. probe + retrieval    — when risk ≥ τ, answers from Wikipedia instead (abstains if retrieval fails)
and benchmarks per-component latency of the live chatbot pipeline.

Usage:
    python scripts/eval_system.py --config configs/qwen2_5_0_5b.yaml --n 250
"""

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_factual  # noqa: E402
from src.features import generate_with_features  # noqa: E402
from src.inference import ProbeGatedGenerator, load_probe  # noqa: E402
from src.prompts import RAG_SYSTEM_PROMPT, chat_prompt  # noqa: E402
from src.retrieval import search_wikipedia  # noqa: E402
from src.train_lib import ActivationData  # noqa: E402
from src.utils import get_device, is_abstention, is_correct, load_config, response_features  # noqa: E402

LATENCY_QUESTIONS = [
    "Who wrote Hamlet?", "What is the capital of Australia?", "Who discovered penicillin?",
    "What is the boiling point of water in Celsius?", "Which planet is known as the Red Planet?",
    "Who painted the Starry Night?", "hi, how are you?", "write a haiku about rain",
    "Who was the first person to walk on the moon?", "What is the largest ocean on Earth?",
    "In which year did the Titanic sink?", "Who developed the theory of relativity?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=250)
    args = ap.parse_args()
    cfg = load_config(args.config)
    mc, tc = cfg["model"], cfg["training"]
    device = get_device()
    ck = cfg["inference"]["checkpoint_dir"]
    R = os.path.join("results", os.path.basename(ck))

    tok = AutoTokenizer.from_pretrained(mc["name"])
    model = AutoModelForCausalLM.from_pretrained(mc["name"], dtype=getattr(torch, mc["dtype"]),
                                                 use_kernels=False).to(device).eval()
    probe, info = load_probe(os.path.join(ck, "best_probe.pt"), device)
    tau = info["threshold"]

    # held-out test questions of the deployed probe (seed 0 split)
    D = ActivationData(cfg["data"]["out_dir"], cfg["data"].get("extra_dirs", []))
    _, _, te = D.split(tc["seeds"][0], tc["val_frac"], tc["test_frac"])
    te = te[np.isin(D.source[te], list(cfg["data"]["datasets"]))]     # real-trivia questions only
    rng = np.random.default_rng(0)
    sample = rng.choice(te, size=min(args.n, len(te)), replace=False)
    aliases = {it["question"]: it["aliases"] for it in load_factual(cfg["data"]["datasets"], cfg["data"]["seed"])}
    X = D.X("resp_mean", info["layers"])[sample]
    with torch.no_grad():
        risk = probe.predict_proba(torch.tensor(X, device=device)).cpu().numpy()
    y = D.y[sample]
    flagged = risk >= tau

    corrector = ProbeGatedGenerator(model, tok, ck, device=device, use_retrieval=True)
    rows = []
    for i, k in enumerate(tqdm(sample, desc="retrieval fallback")):
        m = D.meta[D.keep[k]]
        row = {"question": m["question"], "source": m["source"], "closed_book_correct": int(y[i] == 0),
               "risk": float(risk[i]), "flagged": bool(flagged[i])}
        if flagged[i]:
            # exactly the chatbot's correction step: Wikipedia candidates → reader → confidence + year checks
            cres = {"timings_ms": {}}
            ok = corrector._correct(cres, m["question"], 96)
            row["sources"] = cres.get("sources", [])
            row["rag_answer"] = cres.get("corrected_answer") or cres.get("final_response") or ""
            row["rag_abstained"] = not ok
            row["rag_correct"] = int(ok and is_correct(row["rag_answer"], aliases[m["question"]]))
        rows.append(row)

    n = len(rows)
    acc_plain = np.mean([r["closed_book_correct"] for r in rows])
    ans_b = [r for r in rows if not r["flagged"]]
    fl = [r for r in rows if r["flagged"]]
    rag_answered = [r for r in fl if not r["rag_abstained"]]
    c_correct = sum(r["closed_book_correct"] for r in ans_b) + sum(r["rag_correct"] for r in rag_answered)
    c_answered = len(ans_b) + len(rag_answered)
    system = {
        "n_questions": n, "threshold": tau,
        "A_plain_llm": {"coverage": 1.0, "accuracy_of_answered": float(acc_plain),
                        "wrong_answers_shown": int(sum(1 - r["closed_book_correct"] for r in rows))},
        "B_probe_abstain": {"coverage": len(ans_b) / n,
                            "accuracy_of_answered": float(np.mean([r["closed_book_correct"] for r in ans_b])) if ans_b else None,
                            "wrong_answers_shown": int(sum(1 - r["closed_book_correct"] for r in ans_b))},
        "C_probe_retrieval": {"coverage": c_answered / n, "accuracy_of_answered": c_correct / max(1, c_answered),
                              "wrong_answers_shown": int(c_answered - c_correct),
                              "correct_answers_total": int(c_correct)},
        "flagged_subset": {"n": len(fl),
                           "closed_book_accuracy": float(np.mean([r["closed_book_correct"] for r in fl])) if fl else None,
                           "retrieval_answered": len(rag_answered),
                           "retrieval_accuracy_of_answered": float(np.mean([r["rag_correct"] for r in rag_answered])) if rag_answered else None,
                           "retrieval_correct_over_all_flagged": float(np.mean([r["rag_correct"] for r in fl])) if fl else None},
    }
    system["correct_answers_total"] = {"A": int(sum(r["closed_book_correct"] for r in rows)),
                                       "B": int(sum(r["closed_book_correct"] for r in ans_b)), "C": int(c_correct)}
    print(json.dumps(system, indent=2))

    # ── latency benchmark of the live pipeline ────────────────────────────────
    gen = ProbeGatedGenerator(model, tok, ck, device=device, use_retrieval=False)
    for q in LATENCY_QUESTIONS[:2]:                       # warm-up
        gen.respond(q, max_new_tokens=64, temperature=0)
    t = {"prompt_probes": [], "answer_probe": [], "generation": [], "second_pass_v1": [], "tokens": []}
    for q in LATENCY_QUESTIONS:
        r = gen.respond(q, max_new_tokens=128, temperature=0)
        for k in ("prompt_probes", "answer_probe", "generation"):
            if k in r["timings_ms"]:
                t[k].append(r["timings_ms"][k])
        if r.get("n_tokens"):
            t["tokens"].append(r["n_tokens"])
            ids = tok(chat_prompt(tok, q), return_tensors="pt").input_ids[0]
            resp = tok(r["raw_response"], return_tensors="pt", add_special_tokens=False).input_ids[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            response_features(model, ids, resp)            # what v1 did: a second full forward pass
            torch.cuda.synchronize()
            t["second_pass_v1"].append((time.perf_counter() - t0) * 1000)
    latency = {k: {"median_ms": statistics.median(v), "mean_ms": statistics.mean(v)} for k, v in t.items() if v and k != "tokens"}
    latency["mean_answer_tokens"] = statistics.mean(t["tokens"])
    latency["generation_ms_per_token"] = latency["generation"]["mean_ms"] / latency["mean_answer_tokens"]
    latency["gpu"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(json.dumps(latency, indent=2))

    with open(os.path.join(R, "system_eval.json"), "w") as f:
        json.dump({"system": system, "latency": latency}, f, indent=2)
    with open(os.path.join(R, "system_eval_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
