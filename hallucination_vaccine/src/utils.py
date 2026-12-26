"""Shared helpers: config, checkpoints, answer matching, activation features."""

import os
import re
import random
import string

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_checkpoint(path: str, model: torch.nn.Module, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, model: torch.nn.Module, device: str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return ckpt


# ── Answer normalisation (SQuAD / TriviaQA style) ─────────────────────────────

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_correct(response: str, aliases: list[str]) -> bool:
    """True if any normalised gold alias appears (as whole words) in the normalised response."""
    resp = f" {normalize_answer(response)} "
    for a in aliases:
        na = normalize_answer(a)
        if na and f" {na} " in resp:
            return True
    return False


ABSTAIN_PATTERNS = (
    "not confident", "i don't know", "i do not know", "i'm not sure", "i am not sure",
    "not sure", "cannot answer", "can't answer", "unable to", "no information",
    "can't assist", "cannot assist", "can't help with", "cannot help with", "cannot provide", "can't provide",
)


def is_abstention(response: str) -> bool:
    r = response.lower()
    return any(p in r for p in ABSTAIN_PATTERNS)


# ── Activation features ───────────────────────────────────────────────────────

@torch.no_grad()
def response_features(model, prompt_ids: torch.Tensor, response_ids: torch.Tensor):
    """Run one unpadded forward pass over prompt+response.

    Returns:
        mean_feats: (num_layers+1, hidden) mean-pooled hidden states over response tokens (float32, cpu)
        last_feats: (num_layers+1, hidden) hidden state at last response token
        mean_entropy: mean per-token predictive entropy (nats) over the response
    """
    device = next(model.parameters()).device
    ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0).to(device)
    p = prompt_ids.shape[0]
    out = model(input_ids=ids, output_hidden_states=True)
    hs = torch.stack(out.hidden_states, dim=0)[:, 0]          # (L+1, seq, hidden)
    resp = hs[:, p:, :].float()
    mean_feats = resp.mean(dim=1).cpu()
    last_feats = resp[:, -1, :].cpu()
    logits = out.logits[0, p - 1 : -1, :].float()               # predictions for response tokens
    logp = torch.log_softmax(logits, dim=-1)
    ent = -(logp.exp() * logp).sum(-1).mean().item()
    return mean_feats, last_feats, ent


def select_layers(feats: torch.Tensor, target_layers: list[int]) -> torch.Tensor:
    """feats: (..., L+1, hidden) → (..., hidden*len(target_layers))"""
    sel = feats[..., target_layers, :]
    return sel.reshape(*sel.shape[:-2], -1)
