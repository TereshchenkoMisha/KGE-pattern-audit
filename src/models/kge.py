"""DistMult, ComplEx and RotatE scoring models plus a factory for all four KGE models.

Every model exposes score_triples(triples) -> scores, where a higher score means a
more plausible triple, so training and filtered evaluation can treat them uniformly.
"""

import math

import torch
import torch.nn as nn

from src.models.transe import TransE

MODEL_NAMES = ("transe", "distmult", "complex", "rotate")


class DistMult(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 100):
        super().__init__()
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embeddings.weight)
        nn.init.xavier_uniform_(self.relation_embeddings.weight)

    def embeddings(self, triples):
        return (
            self.entity_embeddings(triples[:, 0]),
            self.relation_embeddings(triples[:, 1]),
            self.entity_embeddings(triples[:, 2]),
        )

    def score_triples(self, triples):
        h, r, t = self.embeddings(triples)
        return (h * r * t).sum(dim=1)

    def forward(self, triples):
        return self.score_triples(triples)


class ComplEx(nn.Module):
    """ComplEx with separate real and imaginary tables (no complex dtype, so it runs on MPS)."""

    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 100):
        super().__init__()
        self.entity_re = nn.Embedding(num_entities, embedding_dim)
        self.entity_im = nn.Embedding(num_entities, embedding_dim)
        self.relation_re = nn.Embedding(num_relations, embedding_dim)
        self.relation_im = nn.Embedding(num_relations, embedding_dim)
        for table in (self.entity_re, self.entity_im, self.relation_re, self.relation_im):
            nn.init.xavier_uniform_(table.weight)

    def embeddings(self, triples):
        h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
        return (
            self.entity_re(h), self.entity_im(h),
            self.relation_re(r), self.relation_im(r),
            self.entity_re(t), self.entity_im(t),
        )

    def score_triples(self, triples):
        h_re, h_im, r_re, r_im, t_re, t_im = self.embeddings(triples)
        # Re(<h, r, conj(t)>)
        return (
            h_re * r_re * t_re
            + h_im * r_re * t_im
            + h_re * r_im * t_im
            - h_im * r_im * t_re
        ).sum(dim=1)

    def forward(self, triples):
        return self.score_triples(triples)


class RotatE(nn.Module):
    """RotatE: tail ~ head * exp(i * phase); score = gamma - ||h o r - t||."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 9.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.entity_re = nn.Embedding(num_entities, embedding_dim)
        self.entity_im = nn.Embedding(num_entities, embedding_dim)
        self.relation_phase = nn.Embedding(num_relations, embedding_dim)

        bound = (gamma + 2.0) / embedding_dim
        nn.init.uniform_(self.entity_re.weight, -bound, bound)
        nn.init.uniform_(self.entity_im.weight, -bound, bound)
        nn.init.uniform_(self.relation_phase.weight, -math.pi, math.pi)

    def embeddings(self, triples):
        h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
        return (
            self.entity_re(h), self.entity_im(h),
            self.entity_re(t), self.entity_im(t),
        )

    def score_triples(self, triples):
        h_re, h_im, t_re, t_im = self.embeddings(triples)
        phase = self.relation_phase(triples[:, 1])
        r_re, r_im = torch.cos(phase), torch.sin(phase)

        diff_re = h_re * r_re - h_im * r_im - t_re
        diff_im = h_re * r_im + h_im * r_re - t_im
        # Sum over dimensions of the modulus of each complex difference.
        distance = torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-12).sum(dim=1)
        return self.gamma - distance

    def forward(self, triples):
        return self.score_triples(triples)


def build_model(config: dict, num_entities: int, num_relations: int) -> nn.Module:
    name = config["model"]
    dim = config["embedding_dim"]
    if name == "transe":
        return TransE(num_entities, num_relations, dim, p_norm=config.get("p_norm", 1))
    if name == "distmult":
        return DistMult(num_entities, num_relations, dim)
    if name == "complex":
        return ComplEx(num_entities, num_relations, dim)
    if name == "rotate":
        return RotatE(num_entities, num_relations, dim, gamma=config.get("gamma", 9.0))
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
