"""
Stage 1 / Stage 3 models (PyG). Architecture matches scripts/05_train_gnn.py TwoStageHeteroGNN:
paper Linear -> hidden, author Embedding -> Linear -> hidden, two hetero layers of SAGEConv
(cites, writes, written_by; per-destination sum over relations) with ReLU, then a classification
head and a regression head on paper states. Differences from Thesis B are limited to:
  * the author embedding table is indexed by the global author id (data["author"].global_idx), so
    one table serves every snapshot;
  * the hetero layer is written out explicitly (same maths as HeteroConv(aggr="sum")) so that the
    cites relation can optionally use WeightedMeanSAGEConv with exp(-alpha * age) edge weights
    (Stage 3; weights live in data["paper", "cites", "paper"].edge_weight);
  * PooledHeteroSAGE mean-pools paper states over the snapshots where the paper exists;
  * ConcatPooledSAGE (variant 1b) concatenates [h_T, mean of earlier-snapshot states, missing flag].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv
from torch_geometric.utils import scatter

CITES = ("paper", "cites", "paper")
WRITES = ("author", "writes", "paper")
WRITTEN_BY = ("paper", "written_by", "author")
EDGE_TYPES = [CITES, WRITES, WRITTEN_BY]


class WeightedMeanSAGEConv(nn.Module):
    """
    SAGEConv (mean aggregation, root weight, bias) with per-edge weights:
        out_i = lin_l( sum_j w_ji x_j / sum_j w_ji ) + lin_r(x_i)
    With all weights equal this is exactly SAGEConv's mean aggregation.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin_l = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: tuple[torch.Tensor, torch.Tensor], edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        x_src, x_dst = x
        src, dst = edge_index
        w = edge_weight.unsqueeze(-1)
        num = scatter(x_src[src] * w, dst, dim=0, dim_size=x_dst.size(0), reduce="sum")
        den = scatter(w, dst, dim=0, dim_size=x_dst.size(0), reduce="sum")
        return self.lin_l(num / den.clamp(min=1e-12)) + self.lin_r(x_dst)


class HeteroLayer(nn.Module):
    """One message-passing layer over the three relations; per-destination sum (HeteroConv aggr='sum')."""

    def __init__(self, hidden: int, cites_weighted: bool):
        super().__init__()
        self.cites_weighted = cites_weighted
        self.cites = WeightedMeanSAGEConv(hidden, hidden) if cites_weighted else SAGEConv(hidden, hidden)
        self.writes = SAGEConv(hidden, hidden)
        self.written_by = SAGEConv(hidden, hidden)

    def forward(self, x_dict: dict, data: HeteroData) -> dict:
        xp, xa = x_dict["paper"], x_dict["author"]
        if self.cites_weighted:
            paper = self.cites((xp, xp), data[CITES].edge_index, data[CITES].edge_weight)
        else:
            paper = self.cites((xp, xp), data[CITES].edge_index)
        paper = paper + self.writes((xa, xp), data[WRITES].edge_index)
        author = self.written_by((xp, xa), data[WRITTEN_BY].edge_index)
        return {"paper": paper, "author": author}


class HeteroSAGEEncoder(nn.Module):
    def __init__(self, paper_in_dim: int, n_global_authors: int, hidden: int = 64, author_dim: int = 32,
                 layers: int = 2, cites_weighted: bool = False):
        super().__init__()
        self.author_emb = nn.Embedding(n_global_authors, author_dim)
        self.paper_lin = nn.Linear(paper_in_dim, hidden)
        self.author_lin = nn.Linear(author_dim, hidden)
        self.layers = nn.ModuleList([HeteroLayer(hidden, cites_weighted) for _ in range(layers)])

    def forward(self, data: HeteroData) -> torch.Tensor:
        x_dict = {
            "paper": self.paper_lin(data["paper"].x),
            "author": self.author_lin(self.author_emb(data["author"].global_idx)),
        }
        for layer in self.layers:
            x_dict = layer(x_dict, data)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        return x_dict["paper"]


class TwoStageHeads(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.cls_head = nn.Linear(in_dim, 1)
        self.reg_head = nn.Linear(in_dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cls_head(h).squeeze(-1), self.reg_head(h).squeeze(-1)


class PaperSAGE(nn.Module):
    """
    2-layer SAGE on the paper-paper cites graph only (no author nodes). Same depth as
    HeteroSAGEEncoder: a linear map into the hidden size, then two SAGEConv layers with ReLU.
    """

    def __init__(self, paper_in_dim: int, hidden: int = 64):
        super().__init__()
        self.lin = nn.Linear(paper_in_dim, hidden)
        self.conv1 = SAGEConv(hidden, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(snapshots) == 1
        data = snapshots[0]
        x = self.lin(data["paper"].x)
        x = F.relu(self.conv1(x, data[CITES].edge_index))
        x = F.relu(self.conv2(x, data[CITES].edge_index))
        return self.heads(x)


class MultiHorizonPaperSAGE(nn.Module):
    """
    Stage 4: same paper–paper SAGE backbone as PaperSAGE, but a single linear head with
    n_horizons outputs that predict log1p(Yk) for k = 1..n_horizons. One snapshot at a time.
    """

    def __init__(self, paper_in_dim: int, hidden: int = 64, n_horizons: int = 5):
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.lin = nn.Linear(paper_in_dim, hidden)
        self.conv1 = SAGEConv(hidden, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.reg_head = nn.Linear(hidden, self.n_horizons)

    def encode(self, data: HeteroData) -> torch.Tensor:
        x = self.lin(data["paper"].x)
        x = F.relu(self.conv1(x, data[CITES].edge_index))
        x = F.relu(self.conv2(x, data[CITES].edge_index))
        return x

    def forward(self, snapshots: list[HeteroData]) -> torch.Tensor:
        assert len(snapshots) == 1
        return self.reg_head(self.encode(snapshots[0]))


class MultiHorizonPooledPaperSAGE(nn.Module):
    """
    Stage 4 pooled stretch: encode each snapshot with a shared PaperSAGE backbone, mean-pool
    paper states over the snapshots where the paper exists (by global_idx), then a five-output
    log1p head on the origin snapshot's pooled states.
    """

    def __init__(self, paper_in_dim: int, n_global_papers: int, hidden: int = 64, n_horizons: int = 5):
        super().__init__()
        self.n_horizons = int(n_horizons)
        self.n_global_papers = int(n_global_papers)
        self.hidden = int(hidden)
        self.lin = nn.Linear(paper_in_dim, hidden)
        self.conv1 = SAGEConv(hidden, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.reg_head = nn.Linear(hidden, self.n_horizons)

    def encode(self, data: HeteroData) -> torch.Tensor:
        x = self.lin(data["paper"].x)
        x = F.relu(self.conv1(x, data[CITES].edge_index))
        x = F.relu(self.conv2(x, data[CITES].edge_index))
        return x

    def forward(self, snapshots: list[HeteroData]) -> torch.Tensor:
        dev = snapshots[0]["paper"].x.device
        acc = torch.zeros(self.n_global_papers, self.hidden, device=dev)
        cnt = torch.zeros(self.n_global_papers, 1, device=dev)
        for snap in snapshots:
            h = self.encode(snap)
            g = snap["paper"].global_idx
            acc = acc.index_add(0, g, h)
            cnt = cnt.index_add(0, g, torch.ones(g.numel(), 1, device=dev))
        pooled = acc / cnt.clamp(min=1.0)
        return self.reg_head(pooled[snapshots[-1]["paper"].global_idx])


class PaperGCN(nn.Module):
    """
    2-layer GCN on the paper-paper cites graph only (no author nodes). GCNConv adds self-loops and
    uses the symmetric normalised adjacency. Same two-stage heads as the SAGE models.
    """

    def __init__(self, paper_in_dim: int, hidden: int = 64):
        super().__init__()
        self.conv1 = GCNConv(paper_in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(snapshots) == 1
        data = snapshots[0]
        x = F.relu(self.conv1(data["paper"].x, data[CITES].edge_index))
        x = F.relu(self.conv2(x, data[CITES].edge_index))
        return self.heads(x)


class PaperGATv2(nn.Module):
    """
    2-layer GATv2 on the paper-paper cites graph only. Hidden 64, 4 heads, no edge attributes.
    Layer 1 concatenates heads (out = hidden); layer 2 averages heads (out = hidden).
    """

    def __init__(self, paper_in_dim: int, hidden: int = 64, heads: int = 4):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.conv1 = GATv2Conv(paper_in_dim, hidden // heads, heads=heads, concat=True, edge_dim=None)
        self.conv2 = GATv2Conv(hidden, hidden, heads=heads, concat=False, edge_dim=None)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(snapshots) == 1
        data = snapshots[0]
        ei = data[CITES].edge_index
        x = F.relu(self.conv1(data["paper"].x, ei))
        x = F.relu(self.conv2(x, ei))
        return self.heads(x)


class SingleSnapshotSAGE(nn.Module):
    """Thesis B model on one snapshot (optionally with Stage 3 weighted cites aggregation)."""

    def __init__(self, paper_in_dim: int, n_global_authors: int, hidden: int = 64, author_dim: int = 32, cites_weighted: bool = False):
        super().__init__()
        self.encoder = HeteroSAGEEncoder(paper_in_dim, n_global_authors, hidden, author_dim, cites_weighted=cites_weighted)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(snapshots) == 1
        return self.heads(self.encoder(snapshots[0]))


class _MultiSnapshotBase(nn.Module):
    def __init__(self, paper_in_dim: int, n_global_authors: int, n_global_papers: int, hidden: int, author_dim: int):
        super().__init__()
        self.encoder = HeteroSAGEEncoder(paper_in_dim, n_global_authors, hidden, author_dim)
        self.n_global_papers = n_global_papers
        self.hidden = hidden

    def mean_states(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean state over the given snapshots per global paper, count per global paper)."""
        dev = snapshots[0]["paper"].x.device
        acc = torch.zeros(self.n_global_papers, self.hidden, device=dev)
        cnt = torch.zeros(self.n_global_papers, 1, device=dev)
        for snap in snapshots:
            h = self.encoder(snap)
            g = snap["paper"].global_idx
            acc = acc.index_add(0, g, h)
            cnt = cnt.index_add(0, g, torch.ones(g.numel(), 1, device=dev))
        return acc / cnt.clamp(min=1.0), cnt


class PooledHeteroSAGE(_MultiSnapshotBase):
    """Shared encoder; paper state = mean of per-snapshot states over the snapshots where the paper exists."""

    def __init__(self, paper_in_dim: int, n_global_authors: int, n_global_papers: int, hidden: int = 64, author_dim: int = 32):
        super().__init__(paper_in_dim, n_global_authors, n_global_papers, hidden, author_dim)
        self.heads = TwoStageHeads(hidden)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, _ = self.mean_states(snapshots)
        return self.heads(pooled[snapshots[-1]["paper"].global_idx])


class ConcatPooledSAGE(_MultiSnapshotBase):
    """
    Variant 1b: heads read [h_T, mean_{t<T} h_t, missing] where h_T is the origin-snapshot state and the
    mean runs over the earlier snapshots in which the paper exists; papers absent from every earlier
    snapshot (published at T) get a zero history vector and missing = 1.
    """

    def __init__(self, paper_in_dim: int, n_global_authors: int, n_global_papers: int, hidden: int = 64, author_dim: int = 32):
        super().__init__(paper_in_dim, n_global_authors, n_global_papers, hidden, author_dim)
        self.heads = TwoStageHeads(2 * hidden + 1)

    def forward(self, snapshots: list[HeteroData]) -> tuple[torch.Tensor, torch.Tensor]:
        origin = snapshots[-1]
        h_T = self.encoder(origin)
        hist, cnt = self.mean_states(snapshots[:-1])
        g = origin["paper"].global_idx
        missing = (cnt[g] == 0).float()
        return self.heads(torch.cat([h_T, hist[g], missing], dim=1))
