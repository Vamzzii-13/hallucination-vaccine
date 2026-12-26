"""Extractive reader for the correction step.

A small model trained to find the exact answer span inside a text (deepset/roberta-base-squad2, 124M params,
~250 MB on the GPU). Much more reliable than asking the 0.5B chat model to read an article, and it can say
"the text does not contain the answer" (SQuAD 2.0 training). The returned answer is always a verbatim span
of the retrieved Wikipedia text, so it cannot invent facts.
"""

import re

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

READER_ID = "deepset/roberta-base-squad2"


class Reader:
    def __init__(self, device="cuda"):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(READER_ID)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForQuestionAnswering.from_pretrained(READER_ID, dtype=dtype).to(device).eval()

    @torch.no_grad()
    def read(self, question: str, context: str, max_answer_tokens: int = 30):
        """Returns (answer_text, confidence, sentence) or (None, null_confidence, None) if no answer is in the text."""
        enc = self.tok(question, context, truncation="only_second", max_length=384, stride=128,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
                       return_tensors="pt")
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        seq_ids = [enc.sequence_ids(i) for i in range(len(enc["input_ids"]))]
        out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
        best = (None, -1e9, None)
        null_best = -1e9
        for i in range(len(enc["input_ids"])):
            s = out.start_logits[i].float().cpu()
            e = out.end_logits[i].float().cpu()
            null_best = max(null_best, (s[0] + e[0]).item())
            ctx_idx = [j for j, sid in enumerate(seq_ids[i]) if sid == 1]
            if not ctx_idx:
                continue
            lo, hi = ctx_idx[0], ctx_idx[-1]
            kk = min(20, hi - lo + 1)
            top_s = torch.topk(s[lo : hi + 1], kk).indices + lo
            top_e = torch.topk(e[lo : hi + 1], kk).indices + lo
            for a in top_s.tolist():
                for b in top_e.tolist():
                    if b < a or b - a + 1 > max_answer_tokens:
                        continue
                    score = (s[a] + e[b]).item()
                    if score > best[1]:
                        st, en = offsets[i][a][0].item(), offsets[i][b][1].item()
                        best = (context[st:en], score, st)
        if best[0] is None or not best[0].strip():
            return None, 0.0, None
        # confidence: softmax-style margin of the best span over "no answer"
        conf = torch.sigmoid(torch.tensor(best[1] - null_best)).item()
        start = best[2]
        sent_start = max(context.rfind(". ", 0, start) + 2, context.rfind("\n", 0, start) + 1, 0)
        ends = [x for x in (context.find(". ", start), context.find("\n", start)) if x != -1]
        sent_end = min(ends) + 1 if ends else len(context)
        sentence = re.sub(r"^\[[^\]]+\]\s*", "", context[sent_start:sent_end].strip())
        return best[0].strip(" ,.;:"), conf, sentence
