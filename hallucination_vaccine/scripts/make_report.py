"""Collect all metrics into results/RESULTS.md (v1 baseline vs v2, Qwen2.5-0.5B).

Usage:
    python scripts/make_report.py
"""

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
TAGS = [("qwen2_5_0_5b", "Qwen2.5-0.5B")]


def load(path):
    p = os.path.join(R, path)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(d, pct=False, digits=3):
    if d is None:
        return "–"
    if pct:
        return f"{d['mean'] * 100:.1f} ± {d['std'] * 100:.1f}%"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


models = [(t, n, load(f"{t}/metrics.json"), load(f"{t}/system_eval.json"), load(f"{t}/router_metrics.json"),
           load(os.path.join("..", "data", t, "extraction_stats.json"))) for t, n in TAGS]
models = [m for m in models if m[2] is not None]
v1 = load("v1_baseline/probe_metrics.json")

L = ["# Hallucination Vaccine — Results (v2)", "",
     "All numbers are measured on an **NVIDIA RTX 3050 Laptop GPU (4 GB)**. Detection metrics are the "
     "**mean ± std over 5 random train/val/test splits** (70/15/15, stratified by dataset and label). "
     "Label 1 = hallucinated answer, 0 = correct (gold-alias match); abstentions are excluded.", ""]

# ── headline ──
L += ["## 1. Headline", "", "| | v1 baseline (0.5B) | " + " | ".join(f"v2 {n}" for _, n, *_ in models) + " |",
      "|---|---|" + "---|" * len(models)]
row = lambda name, v1v, f: L.append(f"| {name} | {v1v} | " + " | ".join(f(m) for m in models) + " |")  # noqa: E731
row("Data", "3,985 TriviaQA, short answers", lambda m: f"{m[2]['n']:,} answers: TriviaQA, NQ, SciQ, PopQA, WebQuestions + {m[2]['per_source_n'].get('trap', 0)} hallucination traps")
row("Answer-probe AUROC", f"{v1['test_auroc']:.3f} (1 split)" if v1 else "–", lambda m: ms(m[2]["E1_E2_detection"]["mlp"]["auroc"]))
row("Entropy AUROC", f"{v1['entropy_baseline_test_auroc']:.3f}" if v1 else "–", lambda m: ms(m[2]["E1_E2_detection"]["entropy_mean"]["auroc"]))
row("Pre-generation probe AUROC", "–", lambda m: ms(next(v for k, v in m[2]["E3_ablations"].items() if k.startswith("PRE"))["auroc"]))
row("Probe cost per answer", "150–240 ms (second forward pass)",
    lambda m: f"{m[3]['latency']['answer_probe']['median_ms']:.2f} ms (no extra pass)" if m[3] else "–")
row("Question router (hand-written test)", "–", lambda m: pct(m[4]["handwritten_heldout"]["accuracy"]) if m[4] else "–")
row("Accuracy of shown answers: plain LLM → probe + refuse", "–",
    lambda m: f"{pct(m[3]['system']['A_plain_llm']['accuracy_of_answered'])} → **{pct(m[3]['system']['B_probe_abstain']['accuracy_of_answered'])}**" if m[3] else "–")
row("Wrong answers shown (of 250): plain → refuse → Wikipedia", "–",
    lambda m: f"{m[3]['system']['A_plain_llm']['wrong_answers_shown']} → **{m[3]['system']['B_probe_abstain']['wrong_answers_shown']}** → {m[3]['system']['C_probe_retrieval']['wrong_answers_shown']}" if m[3] else "–")
TT = load("qwen2_5_0_5b/trap_test.json")


def _trap(f):
    if not TT:
        return "–"
    A, B = TT["sets"]["A_traps_seen_families"], TT["sets"]["B_traps_unseen_families"]
    return f(A, B)


row("Trap questions (false premise / fake entity): invented answers shown AS FACT", "–",
    lambda m: _trap(lambda A, B: f"plain {A['plain_wrong_as_fact'] + B['plain_wrong_as_fact']}/{A['n'] + B['n']} → "
                                 f"**probe {A['probe_wrong_as_fact'] + B['probe_wrong_as_fact']}/{A['n'] + B['n']}**"))
L += ["", "*The rows on probe cost, shown-answer accuracy, wrong answers shown and trap questions come from the end-to-end "
      "tests, which were run on the previous probe checkpoint (before PopQA and WebQuestions were added, "
      "τ = 0.854). The AUROC rows are from the final training run.*"]
HEADLINE = list(L[L.index("## 1. Headline") + 2:])
L.append("")

for tag, name, M, S, RT, X in models:
    det = M["E1_E2_detection"]
    rates = ", ".join("%s: %.0f%%" % (s_, 100 * M["per_source_halluc_rate"][s_]) for s_ in M["per_source_n"])
    L += [f"## 2. {name} — detection", "",
          f"{M['n']:,} labelled answers, hallucination rate {M['hallucination_rate']:.1%} ({rates}).", "",
          "| Method | AUROC | AUPRC |", "|---|---|---|"]
    names = {"mlp": "**MLP activation probe (ours)**", "logreg": "Linear activation probe", "perplexity": "Perplexity",
             "entropy_mean": "Mean token entropy", "entropy_max": "Max token entropy", "length": "Answer length",
             "random": "Random"}
    for k in ["mlp", "logreg", "perplexity", "entropy_mean", "entropy_max", "length", "random"]:
        L.append(f"| {names[k]} | {ms(det[k]['auroc'])} | {ms(det[k]['auprc'])} |")
    L += ["", "**Per dataset (AUROC)**", "", "| Dataset | n | Probe | Entropy | Perplexity |", "|---|---|---|---|---|"]
    for s, d in M["E1_per_source_auroc"].items():
        L.append(f"| {s} | {M['per_source_n'][s]} | {ms(d['mlp'])} | {ms(d['entropy_mean'])} | {ms(d['perplexity'])} |")
    g = M["E6_gate_at_calibrated_threshold"]
    c = M["E6_calibration"]
    L += ["", "**Calibrated gate** (threshold τ chosen on validation: max F1 s.t. ≤10% of correct answers refused)", "",
          "| τ | Precision | Recall | F1 | FIR (correct answers refused) | Intervened | Accuracy of answered |",
          "|---|---|---|---|---|---|---|",
          f"| {ms(g['threshold'], digits=2)} | {ms(g['precision'], True)} | {ms(g['recall'], True)} | {ms(g['f1'], True)} | "
          f"{ms(g['fir'], True)} | {ms(g['intervened'], True)} | {ms(g['accuracy_of_answered'], True)} |", "",
          f"Platt scaling (validation): T = {ms(c['T'], digits=2)}, offset b = {ms(c.get('bias'), digits=2) if c.get('bias') else '–'}; expected calibration error "
          f"{ms(c['ece_before'])} → **{ms(c['ece_after'])}**.", "",
          ]
    L += ["", "**Choosing a threshold** (held-out test split, seed-0 probe) — set it in the chatbot with `HV_THRESHOLD`:", "",
          "| τ | Hallucinations caught (recall) | Correct answers refused (FIR) | Answers refused | Accuracy of shown answers |",
          "|---|---|---|---|---|"]
    for r in M["E6_operating_points_seed0"]:
        tag_ = " (deployed)" if r.get("deployed") else ""
        L.append(f"| {r['threshold']:.2f}{tag_} | {pct(r['recall'])} | {pct(r['fir'])} | {pct(r['intervened'])} | {pct(r['accuracy_of_answered'])} |")
    L += ["", "**Selective answering** — accuracy of the answers kept when the system answers only the least-risky fraction:", "",
          "| Coverage | Probe | Perplexity | Entropy |", "|---|---|---|---|"]
    se = M["E7_selective_accuracy"]
    for pt_ in se["mlp"]:
        L.append(f"| {pt_} | {ms(se['mlp'][pt_], True)} | {ms(se['perplexity'][pt_], True)} | {ms(se['entropy_mean'][pt_], True)} |")
    L += ["", "**Ablations** (3 seeds)", "", "| Variant | Input dim | AUROC | F1 at calibrated τ |", "|---|---|---|---|"]
    for k, v in M["E3_ablations"].items():
        L.append(f"| {k} | {v['dim']} | {ms(v['auroc'])} | {ms(v['f1'], True)} |")
    L += ["", "**Cross-dataset generalisation** (train on the other datasets, test on the unseen one)", "",
          "| Held-out dataset | Probe, dataset unseen | Probe, dataset seen | Entropy |", "|---|---|---|---|"]
    for s, v in M["E4_cross_dataset"].items():
        L.append(f"| {s} | {ms(v['trained_without_it'])} | {ms(v['trained_with_it'])} | {v['entropy_baseline']:.3f} |")
    sw = M["E5_layer_sweep"]
    ba = max(sw, key=lambda r: r["resp_mean"])
    bp = max(sw, key=lambda r: r["prompt_last"])
    L += ["", f"**Layer sweep** (linear probe, one layer at a time): best answer layer **{ba['layer']}** "
          f"(AUROC {ba['resp_mean']:.3f}), best pre-generation layer **{bp['layer']}** ({bp['prompt_last']:.3f}); "
          f"last layer {sw[-1]['resp_mean']:.3f}; embeddings {sw[0]['resp_mean']:.3f}.", ""]
    if S:
        s = S["system"]
        L += [f"### {name} — end-to-end system ({s['n_questions']} held-out questions)", "",
              "| System | Coverage | Accuracy of answers shown | Wrong answers shown | Correct answers |",
              "|---|---|---|---|---|",
              f"| A. Plain LLM | 100% | {pct(s['A_plain_llm']['accuracy_of_answered'])} | {s['A_plain_llm']['wrong_answers_shown']} | {s['correct_answers_total']['A']} |",
              f"| B. + probe, abstain | {pct(s['B_probe_abstain']['coverage'])} | {pct(s['B_probe_abstain']['accuracy_of_answered'])} | {s['B_probe_abstain']['wrong_answers_shown']} | {s['correct_answers_total']['B']} |",
              f"| C. + probe, Wikipedia fallback | {pct(s['C_probe_retrieval']['coverage'])} | {pct(s['C_probe_retrieval']['accuracy_of_answered'])} | {s['C_probe_retrieval']['wrong_answers_shown']} | {s['correct_answers_total']['C']} |",
              "", f"Of the {s['flagged_subset']['n']} flagged questions, the closed-book answer was right "
              f"{pct(s['flagged_subset']['closed_book_accuracy'])} of the time; the retrieval answer was right "
              f"{pct(s['flagged_subset']['retrieval_accuracy_of_answered'])} of the time it answered.", ""]
        lat = S["latency"]
        L += [f"**Latency** ({lat['gpu']}, median): prompt probes (router + pre-generation) "
              f"{lat['prompt_probes']['median_ms']:.1f} ms · answer probe **{lat['answer_probe']['median_ms']:.2f} ms** · "
              f"v1-style second forward pass {lat['second_pass_v1']['median_ms']:.1f} ms · generation "
              f"{lat['generation_ms_per_token']:.1f} ms/token.", ""]
    if RT:
        L += [f"**Question router** (layer {RT['layer']}, linear): test-split AUROC {RT['test_split']['auroc']:.3f}, "
              f"accuracy {pct(RT['test_split']['accuracy'])}; hand-written unseen prompts "
              f"{pct(RT['handwritten_heldout']['accuracy'])} ({RT['handwritten_heldout']['n']} prompts); "
              f"unseen conversational follow-ups {pct(RT.get('heldout_conversational_accuracy'))}; unseen prediction "
              f"questions sent to fact-check {pct(RT.get('heldout_predictions_routed_to_factcheck'))}. Replies to chat-routed "
              f"messages that state facts are fact-checked as well (claim check).", ""]
    if TT:
        L += [f"### {name} — hallucination-trap test (held out, never used in training)", "",
              "Trap questions have a false premise or ask about something that doesn't exist (\"Who was the first person "
              "to walk on Mars?\", \"How many Grammy awards did Isaac Newton win?\"). The probe was also trained on "
              "~440 template-generated traps; set A shares those templates, set B uses question types never seen in training.", "",
              "| Set | n | Plain model: invented answer shown as fact | Probe: shown as fact | Probe: shown with ⚠ warning | Probe: withheld |",
              "|---|---|---|---|---|---|"]
        labels = {"A_traps_seen_families": "A — traps, seen template types", "B_traps_unseen_families": "B — traps, NEW question types",
                  "R_real_questions": "R — real questions (wrong answers)"}
        for k, v in TT["sets"].items():
            L.append(f"| {labels[k]} | {v['n']} | {v['plain_wrong_as_fact']} | **{v['probe_wrong_as_fact']}** | "
                     f"{v['probe_warned']} | {v['probe_withheld']} |")
        R_ = TT["sets"]["R_real_questions"]
        L += ["", f"On the real questions, {R_['probe_right_as_fact']} of {R_['n']} correct answers were shown normally, "
              f"{R_['probe_warned'] - R_['probe_warned_wrong']} correct answers carried a warning and "
              f"{R_['probe_withheld']} was withheld. Future-event questions are answered with an honest "
              "\"this hasn't happened yet\" reply without generating a guess.", ""]
    L += [f"![{name}]({tag}/evaluation.png)", ""]

L += ["## Notes and limitations", "",
      "- Labels come from matching gold answer aliases in the model's free-form answer; paraphrased correct answers "
      "can be counted as hallucinations (label noise).",
      "- The calibrated risk reflects how often *this* model is wrong on these datasets, so typical trivia answers "
      "from a 0.5B model carry high risk.",
      "- The router is trained on Dolly creative/brainstorming prompts and template chit-chat; unusual phrasings can be misrouted.",
      "- Retrieval uses Wikipedia search on the raw question; when search misses, the system abstains.", ""]
open(os.path.join(R, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote results/RESULTS.md")

# keep the README's results table in sync
readme = os.path.join(HERE, "..", "README.md")
txt = open(readme, encoding="utf-8").read()
start, end = "<!-- RESULTS_TABLE -->", "<!-- /RESULTS_TABLE -->"
block = start + "\n" + "\n".join(HEADLINE) + "\n\n" + end
if end in txt:
    txt = txt[: txt.index(start)] + block + txt[txt.index(end) + len(end):]
else:
    txt = txt.replace(start, block)
open(readme, "w", encoding="utf-8").write(txt)
print("updated README results table")
