# Hallucination Vaccine — Results (v2)

All numbers are measured on an **NVIDIA RTX 3050 Laptop GPU (4 GB)**. Detection metrics are the **mean ± std over 5 random train/val/test splits** (70/15/15, stratified by dataset and label). Label 1 = hallucinated answer, 0 = correct (gold-alias match); abstentions are excluded.

## 1. Headline

| | v1 baseline (0.5B) | v2 Qwen2.5-0.5B |
|---|---|---|
| Data | 3,985 TriviaQA, short answers | 13,633 answers: TriviaQA, NQ, SciQ, PopQA, WebQuestions + 441 hallucination traps |
| Answer-probe AUROC | 0.822 (1 split) | 0.824 ± 0.010 |
| Entropy AUROC | 0.721 | 0.692 ± 0.016 |
| Pre-generation probe AUROC | – | 0.803 ± 0.002 |
| Probe cost per answer | 150–240 ms (second forward pass) | 2.53 ms (no extra pass) |
| Question router (hand-written test) | – | 96.7% |
| Accuracy of shown answers: plain LLM → probe + refuse | – | 25.2% → **37.6%** |
| Wrong answers shown (of 250): plain → refuse → Wikipedia | – | 187 → **103** → 139 |
| Trap questions (false premise / fake entity): invented answers shown AS FACT | – | plain 27/32 → **probe 4/32** |

*The rows on probe cost, shown-answer accuracy, wrong answers shown and trap questions come from the end-to-end tests, which were run on the previous probe checkpoint (before PopQA and WebQuestions were added, τ = 0.854). The AUROC rows are from the final training run.*

## 2. Qwen2.5-0.5B — detection

13,633 labelled answers, hallucination rate 76.9% (nq: 86%, popqa: 86%, sciq: 63%, trap: 74%, triviaqa: 73%, webq: 76%).

| Method | AUROC | AUPRC |
|---|---|---|
| **MLP activation probe (ours)** | 0.824 ± 0.010 | 0.937 ± 0.004 |
| Linear activation probe | 0.794 ± 0.010 | 0.921 ± 0.005 |
| Perplexity | 0.696 ± 0.014 | 0.863 ± 0.011 |
| Mean token entropy | 0.692 ± 0.016 | 0.862 ± 0.011 |
| Max token entropy | 0.745 ± 0.010 | 0.899 ± 0.006 |
| Answer length | 0.532 ± 0.017 | 0.780 ± 0.007 |
| Random | 0.493 ± 0.019 | 0.766 ± 0.008 |

**Per dataset (AUROC)**

| Dataset | n | Probe | Entropy | Perplexity |
|---|---|---|---|---|
| nq | 2431 | 0.781 ± 0.027 | 0.637 ± 0.022 | 0.645 ± 0.023 |
| popqa | 2337 | 0.920 ± 0.007 | 0.785 ± 0.026 | 0.796 ± 0.022 |
| sciq | 1499 | 0.605 ± 0.038 | 0.613 ± 0.020 | 0.620 ± 0.018 |
| trap | 441 | 0.982 ± 0.023 | 0.745 ± 0.060 | 0.749 ± 0.053 |
| triviaqa | 4962 | 0.816 ± 0.011 | 0.672 ± 0.029 | 0.669 ± 0.029 |
| webq | 1963 | 0.778 ± 0.017 | 0.681 ± 0.024 | 0.687 ± 0.028 |

**Calibrated gate** (threshold τ chosen on validation: max F1 s.t. ≤10% of correct answers refused)

| τ | Precision | Recall | F1 | FIR (correct answers refused) | Intervened | Accuracy of answered |
|---|---|---|---|---|---|---|
| 0.85 ± 0.01 | 94.5 ± 0.7% | 52.9 ± 1.2% | 67.9 ± 1.1% | 10.3 ± 1.4% | 43.1 ± 1.0% | 36.4 ± 0.7% |

Platt scaling (validation): T = 1.68 ± 0.54, offset b = 1.01 ± 0.17; expected calibration error 0.158 ± 0.026 → **0.022 ± 0.004**.


**Choosing a threshold** (held-out test split, seed-0 probe) — set it in the chatbot with `HV_THRESHOLD`:

| τ | Hallucinations caught (recall) | Correct answers refused (FIR) | Answers refused | Accuracy of shown answers |
|---|---|---|---|---|
| 0.30 | 98.9% | 83.1% | 95.3% | 82.5% |
| 0.40 | 98.0% | 74.8% | 92.7% | 79.3% |
| 0.50 | 95.9% | 65.9% | 89.0% | 71.6% |
| 0.60 | 91.9% | 52.8% | 82.9% | 63.7% |
| 0.70 | 81.8% | 35.0% | 71.0% | 51.8% |
| 0.80 | 64.0% | 13.6% | 52.3% | 41.8% |
| 0.90 | 43.5% | 5.3% | 34.7% | 33.5% |
| 0.85 (deployed) | 55.0% | 8.7% | 44.3% | 37.8% |

**Selective answering** — accuracy of the answers kept when the system answers only the least-risky fraction:

| Coverage | Probe | Perplexity | Entropy |
|---|---|---|---|
| 10% | 69.8 ± 3.6% | 58.6 ± 2.0% | 58.1 ± 2.1% |
| 25% | 54.5 ± 1.9% | 43.3 ± 1.7% | 42.6 ± 1.3% |
| 50% | 39.5 ± 0.8% | 32.6 ± 0.8% | 32.3 ± 1.1% |
| 75% | 29.7 ± 0.2% | 26.7 ± 0.4% | 26.7 ± 0.4% |
| 100% | 23.1 ± 0.0% | 23.1 ± 0.0% | 23.1 ± 0.0% |

**Ablations** (3 seeds)

| Variant | Input dim | AUROC | F1 at calibrated τ |
|---|---|---|---|
| answer-mean, layers [12, 16, 20] (main) | 2688 | 0.828 ± 0.007 | 68.0 ± 1.3% |
| answer-last-token, layers [12, 16, 20] | 2688 | 0.810 ± 0.007 | 63.6 ± 2.2% |
| PRE-GENERATION (prompt last token), layers [12, 16, 20] | 2688 | 0.803 ± 0.002 | 63.7 ± 1.5% |
| last layer only [24] | 896 | 0.804 ± 0.011 | 65.4 ± 1.7% |
| late layers [21..24] | 3584 | 0.808 ± 0.013 | 67.2 ± 1.6% |
| single middle layer [12] | 896 | 0.828 ± 0.006 | 69.5 ± 0.9% |
| every 4th layer | 5376 | 0.826 ± 0.010 | 70.4 ± 1.4% |
| + SupCon loss (w=0.3) | 2688 | 0.830 ± 0.008 | 69.5 ± 0.2% |
| linear head (no hidden layers) | 2688 | 0.822 ± 0.010 | 67.1 ± 0.6% |

**Cross-dataset generalisation** (train on the other datasets, test on the unseen one)

| Held-out dataset | Probe, dataset unseen | Probe, dataset seen | Entropy |
|---|---|---|---|
| nq | 0.771 ± 0.006 | 0.790 ± 0.030 | 0.668 |
| popqa | 0.804 ± 0.019 | 0.918 ± 0.007 | 0.761 |
| sciq | 0.635 ± 0.016 | 0.606 ± 0.038 | 0.610 |
| trap | 0.699 ± 0.017 | 0.977 ± 0.028 | 0.718 |
| triviaqa | 0.739 ± 0.002 | 0.821 ± 0.008 | 0.652 |
| webq | 0.733 ± 0.011 | 0.777 ± 0.021 | 0.649 |

**Layer sweep** (linear probe, one layer at a time): best answer layer **13** (AUROC 0.824), best pre-generation layer **15** (0.808); last layer 0.806; embeddings 0.741.

### Qwen2.5-0.5B — end-to-end system (250 held-out questions)

| System | Coverage | Accuracy of answers shown | Wrong answers shown | Correct answers |
|---|---|---|---|---|
| A. Plain LLM | 100% | 25.2% | 187 | 63 |
| B. + probe, abstain | 66.0% | 37.6% | 103 | 62 |
| C. + probe, Wikipedia fallback | 86.4% | 35.6% | 139 | 77 |

Of the 85 flagged questions, the closed-book answer was right 1.2% of the time; the retrieval answer was right 29.4% of the time it answered.

**Latency** (NVIDIA GeForce RTX 3050 Laptop GPU, median): prompt probes (router + pre-generation) 186.9 ms · answer probe **2.53 ms** · v1-style second forward pass 192.4 ms · generation 172.4 ms/token.

**Question router** (layer 12, linear): test-split AUROC 0.985, accuracy 94.7%; hand-written unseen prompts 96.7% (60 prompts); unseen conversational follow-ups 100.0%; unseen prediction questions sent to fact-check 100.0%. Replies to chat-routed messages that state facts are fact-checked as well (claim check).

### Qwen2.5-0.5B — hallucination-trap test (held out, never used in training)

Trap questions have a false premise or ask about something that doesn't exist ("Who was the first person to walk on Mars?", "How many Grammy awards did Isaac Newton win?"). The probe was also trained on ~440 template-generated traps; set A shares those templates, set B uses question types never seen in training.

| Set | n | Plain model: invented answer shown as fact | Probe: shown as fact | Probe: shown with ⚠ warning | Probe: withheld |
|---|---|---|---|---|---|
| A — traps, seen template types | 20 | 15 | **2** | 7 | 6 |
| B — traps, NEW question types | 12 | 12 | **2** | 4 | 6 |
| R — real questions (wrong answers) | 12 | 1 | **0** | 3 | 1 |

On the real questions, 8 of 12 correct answers were shown normally, 2 correct answers carried a warning and 1 was withheld. Future-event questions are answered with an honest "this hasn't happened yet" reply without generating a guess.

![Qwen2.5-0.5B](qwen2_5_0_5b/evaluation.png)

## Notes and limitations

- Labels come from matching gold answer aliases in the model's free-form answer; paraphrased correct answers can be counted as hallucinations (label noise).
- The calibrated risk reflects how often *this* model is wrong on these datasets, so typical trivia answers from a 0.5B model carry high risk.
- The router is trained on Dolly creative/brainstorming prompts and template chit-chat; unusual phrasings can be misrouted.
- Retrieval uses Wikipedia search on the raw question; when search misses, the system abstains.
