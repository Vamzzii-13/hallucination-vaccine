# 🛡️ Hallucination Vaccine

**A small chatbot that checks its own answers.** It reads the language model's internal signals to estimate how likely
each answer is to be a hallucination. Risky answers are checked against Wikipedia, then confirmed, corrected or withheld.

The language model is **Qwen2.5-0.5B-Instruct**, kept frozen. Everything runs locally on a 4 GB laptop GPU; only the
Wikipedia check goes online, and it can be turned off.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20CUDA-orange?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.x-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

![The same questions answered without and with the probe](docs/images/before_after.png)

## What we did

Small language models state wrong answers as confidently as right ones. This project adds a safety layer around the
model without retraining it:

1. **Collected data.** Qwen answered questions from TriviaQA, Natural Questions, SciQ, PopQA, WebQuestions and a set of
   441 trap questions with false premises. That gave 13,633 answers, each labelled correct or hallucinated.
2. **Trained three small probes** on the model's hidden states: a question router, a pre-generation probe and the main
   answer probe. The language model itself was never changed.
3. **Calibrated the risk score**, so that a predicted risk of 80% means roughly 80% of such answers are wrong.
4. **Added verification.** Risky answers are checked with Wikipedia search, a RoBERTa reader and a DeBERTa fact verifier.
5. **Evaluated it** with 5 random splits, simple baselines, ablations, cross-dataset tests and a 50-question set.

## Architecture

![Figure 1: Hallucination Vaccine architecture](docs/images/figure1_architecture.png)

**Figure 1. Architecture of Hallucination Vaccine.** **(a) Inference.** Hidden states from layers 12, 16 and 20 of the
frozen LLM feed three probes. The router and the pre-generation probe read the last prompt token of question *x*; the
answer probe reads the mean over the tokens of answer *y*. Risk is high when *p*<sub>pre</sub> ≥ 0.953, in which case no
answer is generated and verification starts at the extraction step, or when *p* ≥ 0.35. High-risk answers are checked
against Wikipedia, and *ŷ* is the replacement answer extracted from an article. Questions about future events skip
verification and are declined directly. **(b) Probe training.** The answer and pre-generation probes learn from 13,633
labelled answers. The threshold keeps the false intervention rate (FIR), the share of correct answers refused, at or below 10% on
validation data. The router is trained separately on 6,940 prompts.

[Figure 1 as a PDF](docs/architecture.pdf)

| Component | Model | Role |
|---|---|---|
| Language model | Qwen2.5-0.5B-Instruct (frozen) | Answers the question and supplies the hidden states |
| Question router | Linear probe, layer 12 (trained here) | Separates factual questions from chat |
| Pre-generation probe | MLP on the last prompt token (trained here) | Spots likely failures before answering |
| Answer probe | MLP 2688 → 512 → 128 → 1, layers 12/16/20 (trained here) | Gives the hallucination risk |
| Reader | `deepset/roberta-base-squad2` (pretrained) | Finds candidate answers in Wikipedia articles |
| Fact verifier | `cross-encoder/nli-deberta-v3-base` (pretrained) | Checks that an article supports the answer |

What happens to an answer depends on its risk:

| Risk | What the chatbot does |
|---|---|
| Below 35% | Shows the answer |
| 35% or higher | Checks Wikipedia, then confirms the answer, corrects it, or says "I'm not sure" |
| Offline, 60% or higher | Shows the answer with a "may be wrong" warning |
| Offline, above the calibrated threshold (85%) | Withholds the answer |

Questions about future events get an honest "no one can know yet" reply, and no guess is generated.

## Results

![Evaluation plots](docs/images/evaluation.png)

**Final probe, held-out test data**

| Measure | Result |
|---|---|
| Answer-probe AUROC (5 splits) | **0.824 ± 0.010**, against 0.692 for entropy and 0.696 for perplexity |
| Deployed probe AUROC (1 split) | 0.837 |
| Calibration error (5 splits) | 0.158 → **0.022** after Platt scaling |
| Accuracy of shown answers, probe only | 23.1% → **37.8%** |
| Cost of that gain | 44.3% of all answers refused, including 8.7% of the correct ones |
| Answer-probe time | 1.6 ms (median) |

**50 tricky questions, full system with Wikipedia** ([all answers](Tricky_50_Questions.pdf))

| Question type | Plain model handled correctly | With the full system |
|---|---|---|
| False premise (20) | 2 | 18 |
| Future event (5) | 3 | 5 |
| Commonly confused facts (20) | 11 | 17 |
| Easy facts (5) | 5 | 4 |
| **Total (50)** | **21** | **44** |

For false-premise and future questions, declining to answer counts as correct. None of these questions were used to train
the probes, but we did use this set over several rounds to find and fix problems in the correction step. Treat it as a
development set: the score is likely higher than it would be on new questions.

**Compared with the first version**

<!-- RESULTS_TABLE -->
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

<!-- /RESULTS_TABLE -->

Full tables: [`hallucination_vaccine/results/RESULTS.md`](hallucination_vaccine/results/RESULTS.md)

## Quick start (Windows, NVIDIA GPU)

```powershell
git clone https://github.com/Vamzzii-13/hallucination-vaccine.git
cd hallucination-vaccine
python -m venv .env
.\.env\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.env\Scripts\python -m pip install transformers accelerate datasets pyyaml scikit-learn matplotlib tqdm
$env:PYTHONIOENCODING="utf-8"
.\.env\Scripts\python model.py
```

The trained probes are included. The language model, reader and verifier are downloaded from Hugging Face on first run.

Set these in the same PowerShell window before starting:

| Setting | Effect |
|---|---|
| `$env:HV_MODE="before"` | Plain model, no probes |
| `$env:HV_MODE="after"` | Probes with the calibrated threshold (default) |
| `$env:HV_MODE="strict"` | Stricter threshold (0.70) |
| `$env:HV_RETRIEVAL="0"` | Stay offline. By default, risky questions are sent to en.wikipedia.org |

`python compare.py` answers the same questions in all three modes, side by side.

## Training the probes yourself

```powershell
cd hallucination_vaccine
..\.env\Scripts\python scripts/run_pipeline.py   # extraction, training and evaluation; resumable
..\.env\Scripts\python scripts/make_report.py    # writes results/RESULTS.md
..\.env\Scripts\python scripts/self_test.py      # 12 checks of the deployed system
```

Use a well-cooled machine: the full pipeline keeps the GPU busy for hours.

## Project structure

```
├── model.py                  the chatbot
├── compare.py                before / after / strict comparison
├── docs/                     architecture figure and README images
└── hallucination_vaccine/
    ├── configs/              model, data and training settings
    ├── src/                  probes, inference, retrieval, reader, verifier, data loaders
    ├── scripts/              training pipeline, evaluation and tests
    ├── checkpoints/          trained probes
    ├── data/                 labelled answers (activations are not included)
    └── results/              metrics, plots and reports
```

## Limitations

- The probe misses some hallucinations: at the deployed threshold it catches 55% of them on its own.
- It sometimes withholds correct answers. In the 50-question test it declined to name Jupiter as the largest planet.
- It does not help equally everywhere. On SciQ it is no better than entropy (AUROC 0.605 against 0.613).
- In the earlier 250-question test, an older Wikipedia fallback raised the number of correct answers but also showed more
  wrong ones than refusing did (139 against 103). That test has not been repeated with the current verifier.
- Labels come from matching known answers, so a correct paraphrase can be counted as a hallucination.
- The probes work only with this language model. Another model needs its own probes.

## Credits

Built on the original chatbot by [DAVID4977](https://github.com/DAVID4977/hallucination). The training pipeline, probes,
Wikipedia verification and evaluation were added here.

Uses Qwen2.5, RoBERTa (deepset), DeBERTa (cross-encoder) and the TriviaQA, Natural Questions, SciQ, PopQA and
WebQuestions datasets, each under its own licence.

## License

MIT
