"""Probes on LLM hidden activations.

HallucinationProbe : MLP → P(hallucination). Stores feature standardisation and a calibration
                     temperature as buffers, so a checkpoint is self-contained.
LinearProbe        : logistic-regression probe (used for the question-type router and as a baseline).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HallucinationProbe(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(512, 128), dropout: float = 0.3):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        self.register_buffer("temperature", torch.ones(()))   # post-hoc calibration (Platt scaling):
        self.register_buffer("calib_bias", torch.zeros(()))   #   p = sigmoid(logit / temperature + calib_bias)
        layers, d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-6))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate representation (used by the supervised-contrastive loss)."""
        return self.net[:-1]((x - self.feat_mean) / self.feat_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw (uncalibrated) logits, shape (batch,)."""
        return self.net[-1](self.embed(x)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, calibrated: bool = True) -> torch.Tensor:
        self.eval()
        z = self.forward(x)
        return torch.sigmoid(z / self.temperature + self.calib_bias if calibrated else z)


class LinearProbe(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear((x - self.feat_mean) / self.feat_std).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return torch.sigmoid(self.forward(x))


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised embeddings."""
    z = F.normalize(emb, dim=-1)
    sim = z @ z.T / tau
    n = len(labels)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return emb.sum() * 0
    return -((log_prob * pos).sum(1)[valid] / n_pos[valid]).mean()
