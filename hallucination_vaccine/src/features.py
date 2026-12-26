"""Zero-extra-pass feature capture.

Everything the probes need is recorded *while the model generates*:
  * hidden states of every layer (from generate(output_hidden_states=True))
  * per-step predictive entropy and chosen-token log-prob (from a LogitsProcessor
    that sees the logits before temperature / top-p)

The same function is used for building the training set and inside the chatbot,
so training and deployment features are computed identically and no second
forward pass over the answer is ever needed.

Features returned per sample (all shaped (num_layers+1, hidden), fp32, cpu):
  prompt_last : hidden state at the last prompt token  -> available BEFORE generation
  resp_mean   : mean over answer tokens
  resp_last   : last answer token
"""

from dataclasses import dataclass, field

import torch
from transformers import LogitsProcessor, LogitsProcessorList


class StatsRecorder(LogitsProcessor):
    """Records entropy of every step and log-prob of the token chosen at the previous step."""

    def __init__(self):
        self.entropy = []      # list of (B,) per step
        self.logprob = []      # list of (B,) chosen-token log-prob per step (filled one step late)
        self._prev_logp = None

    def __call__(self, input_ids, scores):
        logp = torch.log_softmax(scores.float(), dim=-1)
        if self._prev_logp is not None:
            self.logprob.append(self._prev_logp.gather(1, input_ids[:, -1:]).squeeze(1))
        self.entropy.append(-(logp.exp() * logp).sum(-1))
        self._prev_logp = logp
        return scores

    def finish(self, last_tokens):
        if self._prev_logp is not None:
            self.logprob.append(self._prev_logp.gather(1, last_tokens.view(-1, 1)).squeeze(1))
            self._prev_logp = None


@dataclass
class GenResult:
    response: str
    response_ids: torch.Tensor
    n_tokens: int
    truncated: bool
    prompt_last: torch.Tensor | None = None
    resp_mean: torch.Tensor | None = None
    resp_last: torch.Tensor | None = None
    entropy_mean: float = float("nan")
    entropy_max: float = float("nan")
    logprob_mean: float = float("nan")
    extra: dict = field(default_factory=dict)


def stop_token_ids(tok) -> set:
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return {i for i in ids if i is not None}


@torch.no_grad()
def generate_with_features(model, tok, prompts, max_new_tokens=64, do_sample=False,
                           temperature=None, top_p=None, layers=None, feature_tokens=None,
                           past_key_values=None):
    """Batched generation that also returns probe features. `prompts` are chat-formatted strings.

    layers: optional list of hidden_states indices to keep (saves memory); default all.
    feature_tokens: pool answer features over at most this many leading answer tokens
                    (keeps long chatbot answers comparable to the training data).
    """
    device = next(model.parameters()).device
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    rec = StatsRecorder()
    kw = dict(do_sample=do_sample)
    if do_sample:
        kw.update(temperature=temperature, top_p=top_p)
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    if past_key_values is not None:                 # reuse a prompt cache (covers all but the last prompt token)
        kw["cache"] = past_key_values               # transformers 5 name (was past_key_values)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, logits_processor=LogitsProcessorList([rec]),
                         output_hidden_states=True, return_dict_in_generate=True,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
    plen = enc.input_ids.shape[1]
    seqs = out.sequences
    gen = seqs[:, plen:]
    rec.finish(gen[:, -1])
    n_steps = gen.shape[1]
    hs = out.hidden_states                     # tuple(steps) of tuple(L+1) tensors
    L = len(hs[0])
    keep = list(range(L)) if layers is None else list(layers)

    prompt_last = torch.stack([hs[0][l][:, -1, :] for l in keep], dim=1).float()      # (B, K, H)
    # hidden states of generated tokens: step s (s>=1) holds the token generated at step s-1
    if n_steps > 1:
        step_h = torch.stack([torch.stack([hs[s][l][:, 0, :] for l in keep], dim=1)
                              for s in range(1, n_steps)], dim=1).float()              # (B, S-1, K, H)
    else:
        step_h = None
    ent = torch.stack(rec.entropy, dim=1)        # (B, S)
    lp = torch.stack(rec.logprob, dim=1)         # (B, S)

    stops = stop_token_ids(tok)
    results = []
    for b in range(len(prompts)):
        g = gen[b].tolist()
        n = next((k for k, t in enumerate(g) if t in stops), None)
        truncated = n is None
        n = n_steps if truncated else n
        resp_ids = gen[b, :n].cpu()
        r = GenResult(response=tok.decode(resp_ids, skip_special_tokens=True).strip(),
                      response_ids=resp_ids, n_tokens=n, truncated=truncated,
                      prompt_last=prompt_last[b].cpu())
        if n > 0:
            r.entropy_mean = ent[b, :n].mean().item()
            r.entropy_max = ent[b, :n].max().item()
            r.logprob_mean = lp[b, :n].mean().item()
            m = min(n, n_steps - 1)              # answer tokens whose hidden state was computed
            if feature_tokens:
                m = min(m, feature_tokens - 1)   # matches training (max_new_tokens answers → ≤ max-1 states)
            if m > 0:
                h = step_h[b, :m]                # (m, K, H)
                r.resp_mean = h.mean(0).cpu()
                r.resp_last = h[-1].cpu()
        results.append(r)
    return results
