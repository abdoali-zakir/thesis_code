"""Registry gate: a missing file leaves exactly the Thesis B model catalog."""

from pathlib import Path

from backend.data_store import build_model_ids, thesis_b_model_ids


def test_missing_registry_is_thesis_b_only(tmp_path: Path):
    missing = tmp_path / "registry.json"
    ids = build_model_ids(missing)
    assert list(ids) == ["baseline_stageBC", "gnn"]
    base = thesis_b_model_ids()
    for mid in base:
        assert ids[mid]["label"] == base[mid]["label"]
        assert ids[mid]["pred_col"] == base[mid]["pred_col"]
        assert ids[mid]["will_gain_col"] == base[mid]["will_gain_col"]
        assert ids[mid]["score_col"] == base[mid]["score_col"]
        assert "cohort" not in ids[mid]


def test_registry_adds_models_without_replacing_thesis_b(tmp_path: Path):
    path = tmp_path / "registry.json"
    path.write_text(
        """
        {"models": [
          {"id": "baseline_stageBC", "label": "replaced", "path": "models/x.csv",
           "pred_col": "a", "will_gain_col": "b", "score_col": "c"},
          {"id": "gcn", "label": "2-layer GCN", "path": "models/cdchgn_style/stage1_gcn/predictions.csv",
           "pred_col": "predicted_growth", "will_gain_col": "predicted_will_gain",
           "score_col": "predicted_prob", "cohort": "Track A", "protocol": "tuning slice",
           "note": "CDCHGN-style reimplementation, not a CDCHGN reproduction."}
        ]}
        """,
        encoding="utf-8",
    )
    ids = build_model_ids(path)
    assert list(ids)[:2] == ["baseline_stageBC", "gnn"]
    assert ids["baseline_stageBC"]["label"] == thesis_b_model_ids()["baseline_stageBC"]["label"]
    assert ids["baseline_stageBC"]["pred_col"] == "predicted_growth_stageC"
    assert "gcn" in ids
    assert ids["gcn"]["cohort"] == "Track A"
    assert ids["gcn"]["path"].name == "predictions.csv"
