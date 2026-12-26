# Hallucination Probe — Results

**Backbone:** Qwen/Qwen2.5-0.5B-Instruct  |  **Device:** cuda (NVIDIA GeForce RTX 3050 Laptop GPU)
**Dataset:** TriviaQA (rc.nocontext, validation), 4000 questions sampled

## Data
| | |
|---|---|
| Questions asked | 4000 |
| Abstentions dropped | 15 |
| Labelled samples | 3985 |
| Correct (label 0) | 735 |
| Hallucinated (label 1) | 3250 |
| Model accuracy (on answered) | 18.4% |
| Split train / val / test | 2789 / 598 / 598 |

## Probe (MLP [512, 128], layers [12, 16, 20], mean-pooled)
| Metric | MLP probe | Entropy baseline |
|---|---|---|
| Test AUROC | **0.8223** | 0.7213 |
| Test AUPRC | **0.9508** | 0.9187 |
| AUPRC random baseline | 0.8161 | |
| Val AUROC (best epoch 4) | 0.8618 | |

| Threshold | Accuracy | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|---|
| 0.50 | 0.793 | 0.917 | 0.820 | 0.866 | 72.9% |
| 0.65 (chatbot abstain) | 0.744 | 0.933 | 0.740 | 0.825 | 64.7% |

## Selective answering (test set)
| Coverage | Accuracy w/ probe | Accuracy w/ entropy |
|---|---|---|
| 25% | 47.0% | 35.6% |
| 50% | 31.4% | 28.4% |
| 75% | 23.9% | 23.0% |
| 100% | 18.4% | 18.4% |

## Layer sweep (linear probe)
Best single layer: **14** (mean-pooled AUROC 0.8069)

| Layer | Mean-pool AUROC | Last-token AUROC |
|---|---|---|
| 0 | 0.6323 | 0.5665 |
| 1 | 0.6914 | 0.6368 |
| 2 | 0.6777 | 0.6263 |
| 3 | 0.6860 | 0.6390 |
| 4 | 0.6990 | 0.6724 |
| 5 | 0.6961 | 0.7113 |
| 6 | 0.7135 | 0.6782 |
| 7 | 0.7423 | 0.7150 |
| 8 | 0.7513 | 0.7025 |
| 9 | 0.7555 | 0.7119 |
| 10 | 0.7549 | 0.7401 |
| 11 | 0.7612 | 0.7548 |
| 12 | 0.7941 | 0.7663 |
| 13 | 0.7985 | 0.7715 |
| 14 | 0.8069 | 0.7854 |
| 15 | 0.8027 | 0.7933 |
| 16 | 0.7904 | 0.8172 |
| 17 | 0.7799 | 0.7658 |
| 18 | 0.7791 | 0.7623 |
| 19 | 0.7539 | 0.7517 |
| 20 | 0.7356 | 0.7761 |
| 21 | 0.7800 | 0.7770 |
| 22 | 0.7700 | 0.7725 |
| 23 | 0.7695 | 0.7775 |
| 24 | 0.7636 | 0.7949 |

![evaluation](evaluation.png)
