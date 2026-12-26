"""Fact verifier (natural language inference).

Given a Wikipedia passage (premise) and a statement (hypothesis), returns the probability that the passage
SUPPORTS the statement and the probability that it CONTRADICTS it. Used to
  * confirm the model's own answer ("verified by Wikipedia"), and
  * accept a correction only if the passage supports the full claim — so "Napoleon won Waterloo in 1815"
    is rejected even though the article does contain "1815".
Model: cross-encoder/nli-deberta-v3-base (~184M parameters, ~370 MB in fp16).
"""

import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_ID = "cross-encoder/nli-deberta-v3-base"


class Verifier:
    def __init__(self, device="cuda"):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(NLI_ID)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_ID, dtype=dtype).to(device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = labels["entailment"], labels["contradiction"]

    @torch.no_grad()
    def check(self, premise: str, hypothesis: str):
        """Returns (p_supported, p_contradicted) for the best-matching short passage.
        NLI models are trained on short premises, so the text is split into windows of 1-3 sentences
        (long windows give unreliable scores); the window that best supports the statement is used."""
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", premise) if x.strip()][:40]
        if not sents:
            return 0.0, 0.0
        windows = []
        for i in range(len(sents)):                          # single sentences and adjacent pairs only:
            for n in (1, 2):                                 # gluing distant text together confuses the model
                if i + n <= len(sents):
                    windows.append(" ".join(sents[i : i + n]))
        windows = list(dict.fromkeys(windows))[:60]
        enc = self.tok(windows, [hypothesis] * len(windows), truncation="only_first", max_length=256,
                       padding=True, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)
        ent, con = probs[:, self.i_ent], probs[:, self.i_con]
        best = int(torch.argmax(ent - con))
        self.last_max_contradiction = con.max().item()         # strongest contradiction anywhere in the text
        return ent[best].item(), con[best].item()
