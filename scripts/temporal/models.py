"""
Stage 1 models (PyG). Architecture matches scripts/05_train_gnn.py TwoStageHeteroGNN exactly:
paper Linear -> hidden, author Embedding -> Linear -> hidden, two HeteroConv layers of SAGEConv
(cites, writes, written_by; aggr="sum") with ReLU, then a classification head and a regression
head on paper states. Differences from Thesis B are limited to:
  * the author embedding table is indexed by the global author id (data["author"].global_idx), so
    one table serves every snapshot;
  * PooledHeteroSAGE runs the same encoder on several snapshots and mean-pools paper states over
    the snapshots where the paper exists before applying the heads.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

EDGE_TYPES = [("paper", "cites", "paper"), ("author", "writes", "paper"), ("paper", "written_by", "author")]


class HeteroSAGEEncoder(nn.Module):
    def __init__(self, paper_in_dim: int, n_global_authors: int, hidden: int = 64, author_dim: int = 32, layers: int = 2):
        super().__init__()
        self.author_emb = nn.Embedding(n_global_authors, author_dim)
        self.paper_lin = nn.Linear(paper_in_dim, hidden)
        self.author_lin = nn.Linear(author_dim, hidden)
        self.convs = nn.ModuleList([
            HeteroConv({et: SAGEConv(hidden, hidden) for et in EDGE_TYPES}, aggr="sum") for _ in range(layers)
        ])

    def forward(self, data: HeteroData) -> torch.Tensor:
        x_dict = {
            "paper": self.paper_lin(data["paper"].x),
            "author": self.author_lin(self.author_emb(data["author"].global_idx)),
        }
        ei = {et: data[et].edge_index for et in EDGE_TYPES}
        for conv in self.convs:
            x_dict = conv(x_dict, ei)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        return x_dict["paper"]


class TwoStageHeads(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.cls_head = nn.Linear(hidden, 1)
        self.reg_head = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cls_head(h).squeeze(-1), self.reg_head(h).squeeze(-1)


class SingleSnapshotSAGE(nn.Module):
    """Thesis B model on one snapshot."""

    def __init__(self, paper_in_dim: int, n_global_authors: int, hidden: int = 64, author_dim: int = 32):
        super().__init__()
        self.encoder = HeteroSAGEEncoder(paper_in_dim, n_global_authors, hidden, author_dim)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(snapshots) == 1
        return self.heads(self.encoder(snapshots[0]))


class PooledHeteroSAGE(nn.Module):
    """
    Shared encoder over several snapshots; paper state = mean of per-snapshot states over the
    snapshots where the paper exists. Heads are applied to the pooled state and read out in the
    node order of the LAST snapshot (the origin), which carries labels and masks.
    """

    def __init__(self, paper_in_dim: int, n_global_authors: int, n_global_papers: int, hidden: int = 64, author_dim: int = 32):
        super().__init__()
        self.encoder = HeteroSAGEEncoder(paper_in_dim, n_global_authors, hidden, author_dim)
        self.heads = TwoStageHeads(hidden)
        self.n_global_papers = n_global_papers
        self.hidden = hidden

    def pooled_states(self, snapshots: list[HeteroData]) -> torch.Tensor:
        dev = snapshots[0]["paper"].x.device
        acc = torch.zeros(self.n_global_papers, self.hidden, device=dev)
        cnt = torch.zeros(self.n_global_papers, 1, device=dev)
        for snap in snapshots:
            h = self.encoder(snap)
            g = snap["paper"].global_idx
            acc = acc.index_add(0, g, h)
            cnt = cnt.index_add(0, g, torch.ones(g.numel(), 1, device=dev))
        return acc / cnt.clamp(min=1.0)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pooled_states(snapshots)
        origin = snapshots[-1]
        return self.heads(pooled[origin["paper"].global_idx])
