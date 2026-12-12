"""Leakage / equivalence tests for paper–paper recency GATv2 (root-skip GATv2)."""

from __future__ import annotations

import copy

import torch
from torch_geometric.data import HeteroData

from scripts.temporal.models import CITES, PaperRecencyGAT


def _toy(T: int = 2024) -> HeteroData:
    data = HeteroData()
    data["paper"].x = torch.randn(4, 8)
    data["paper"].year = torch.tensor([2018, 2020, 2022, 2024], dtype=torch.long)
    data[CITES].edge_index = torch.tensor([[1, 2, 3], [0, 0, 1]], dtype=torch.long)
    src = data[CITES].edge_index[0]
    data[CITES].age = (T - data["paper"].year[src]).clamp(min=0).float()
    return data


def _copy_shared(ctrl: PaperRecencyGAT, other: PaperRecencyGAT) -> None:
    """Copy backbone weights that exist in both control and alpha/t2v models."""
    with torch.no_grad():
        for a, b in ((ctrl.conv1, other.conv1), (ctrl.conv2, other.conv2)):
            b.lin_l.weight.copy_(a.lin_l.weight)
            if hasattr(b, "lin_r") and b.lin_r is not None and a.lin_r is not None:
                b.lin_r.weight.copy_(a.lin_r.weight)
            b.att.copy_(a.att)
            if b.bias is not None and a.bias is not None:
                b.bias.copy_(a.bias)
        other.root1.weight.copy_(ctrl.root1.weight)
        other.root1.bias.copy_(ctrl.root1.bias)
        other.root2.weight.copy_(ctrl.root2.weight)
        other.root2.bias.copy_(ctrl.root2.bias)
        other.heads.load_state_dict(ctrl.heads.state_dict())


def test_attention_logits_use_only_snapshot_edges():
    torch.manual_seed(0)
    data = _toy()
    model = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="alpha_bias", alpha_init=0.1)
    model.eval()
    data_sub = copy.deepcopy(data)
    data_sub[CITES].edge_index = data[CITES].edge_index[:, :2]
    data_sub[CITES].age = data[CITES].age[:2]
    with torch.no_grad():
        full = model.attention_logits_layer1(data)
        sub = model.attention_logits_layer1(data_sub)
    assert torch.allclose(full[:2], sub, atol=1e-5, rtol=1e-5)


def test_logits_invariant_to_year_corruption_when_ages_preattached():
    torch.manual_seed(1)
    data = _toy()
    model = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="time2vec", t2v_dim=8)
    model.eval()
    with torch.no_grad():
        before = model.attention_logits_layer1(data).clone()
    data["paper"].year[0] = 1990
    with torch.no_grad():
        after = model.attention_logits_layer1(data)
    assert torch.allclose(before, after, atol=1e-6, rtol=1e-6)


def test_control_equals_alpha_fixed_at_zero():
    """Control is alpha_bias with alpha frozen at 0; identical weights → identical outputs."""
    torch.manual_seed(2)
    data = _toy()
    ctrl = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="none")
    alpha0 = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="alpha_bias", fix_alpha=0.0)
    alpha0.load_state_dict(ctrl.state_dict())
    assert float(ctrl.conv1.alpha.abs().max()) == 0.0
    assert float(alpha0.conv1.alpha.abs().max()) == 0.0
    ctrl.eval()
    alpha0.eval()
    with torch.no_grad():
        lc, rc = ctrl([data])
        la, ra = alpha0([data])
    assert torch.allclose(lc, la, atol=1e-5, rtol=1e-5)
    assert torch.allclose(rc, ra, atol=1e-5, rtol=1e-5)


def test_alpha_bias_changes_logits_when_alpha_nonzero():
    torch.manual_seed(3)
    data = _toy()
    m0 = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="alpha_bias", fix_alpha=0.0)
    m1 = PaperRecencyGAT(8, hidden=16, heads=4, time_mode="alpha_bias", fix_alpha=0.5)
    _copy_shared(m0, m1)
    with torch.no_grad():
        m1.conv1.alpha.fill_(0.5)
        m1.conv2.alpha.fill_(0.5)
    m0.eval()
    m1.eval()
    with torch.no_grad():
        z0 = m0.attention_logits_layer1(data)
        z1 = m1.attention_logits_layer1(data)
    assert not torch.allclose(z0, z1, atol=1e-5)
