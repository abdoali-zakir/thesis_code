"""
Shared embedding / cluster feature blocks for tabular lag LightGBM and sage_cites GNN.

Blocks (docs/GROUND_RULES.md i–k):
  keyword     MiniLM keyword string → KMeans k∈{20,50} → 16-d cluster embedding each
  trajectory  normalised cites/year since pub up to T → KMeans k∈{8,16} → 16-d each
  both        keyword + trajectory
  title_abs   MiniLM(title+abstract, 256 tokens) → PCA 32 → train-cohort standardise
  zeros_*     zero-column control matching a block's width

Every clusterer and PCA is fit on train-cohort ids only. Embeddings are cached under
models/cdchgn_style/cache/. After construction, continuous columns are train-standardised
and clipped to |z|≤20.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
STYLE = ROOT / "models" / "cdchgn_style"
CACHE = STYLE / "cache"
ABS_SCALE_CAP = 20.0
EMB_DIM = 16
TITLE_PCA_DIM = 32
MAX_SEQ_TOKENS = 256
MINILM = "all-MiniLM-L6-v2"
KEYWORD_KS = (20, 50)
TRAJ_KS = (8, 16)

BlockName = Literal[
    "keyword",
    "trajectory",
    "both",
    "title_abs",
    "zeros_keyword",
    "zeros_trajectory",
    "zeros_both",
    "zeros_title_abs",
]


def _ensure_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)


def _hash_ids(ids: Iterable[str]) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(i.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def load_subset_fields(path: Path) -> dict[str, dict]:
    """paper_id -> {title, abstract, keywords_text, year}."""
    out: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec.get("id")
            if not isinstance(pid, str) or not pid:
                continue
            kw = rec.get("keywords") or []
            if isinstance(kw, str):
                kw_text = kw.strip()
            else:
                kw_text = " ".join(x.strip() for x in kw if isinstance(x, str) and x.strip())
            out[pid] = {
                "title": (rec.get("title") or "").strip(),
                "abstract": (rec.get("abstract") or "").strip(),
                "keywords_text": kw_text,
                "year": int(rec["year"]) if rec.get("year") is not None else None,
            }
    return out


def encode_texts(ids: list[str], texts: list[str], cache_stem: str) -> np.ndarray:
    """Encode with all-MiniLM-L6-v2; cache by id list hash. Truncation via tokenizer max length."""
    _ensure_cache()
    tag = _hash_ids(ids)
    ids_path = CACHE / f"{cache_stem}_{tag}_ids.json"
    emb_path = CACHE / f"{cache_stem}_{tag}.npy"
    # also accept legacy keyword cache at STYLE root
    if cache_stem == "keyword_emb":
        legacy_ids = STYLE / "keyword_emb_ids.json"
        legacy_emb = STYLE / "keyword_emb.npy"
        if legacy_ids.is_file() and legacy_emb.is_file():
            cached = json.loads(legacy_ids.read_text(encoding="utf-8"))
            if cached == ids:
                emb = np.load(legacy_emb).astype(np.float32)
                print(f"loaded legacy keyword cache {emb.shape}")
                return emb
    if ids_path.is_file() and emb_path.is_file():
        cached = json.loads(ids_path.read_text(encoding="utf-8"))
        if cached == ids:
            emb = np.load(emb_path).astype(np.float32)
            print(f"loaded cache {emb_path.name} {emb.shape}")
            return emb

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MINILM)
    # MiniLM default max_seq_length is 256; set explicitly for title/abstract protocol
    model.max_seq_length = MAX_SEQ_TOKENS
    emb = model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    np.save(emb_path, emb)
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    print(f"encoded {cache_stem} {emb.shape} → {emb_path}")
    return emb


def trajectory_matrix(
    timeline: dict,
    ids: list[str],
    years: list[int],
    origin: int,
) -> np.ndarray:
    """
    For each paper: citations in calendar years [pub_year, origin], L1-normalised.
    Fixed width origin - min_year + 1 with trailing zeros for short careers.
    Years after origin are never read.
    """
    min_year = min(years) if years else origin
    width = origin - min_year + 1
    X = np.zeros((len(ids), width), dtype=np.float64)
    for i, (pid, y) in enumerate(zip(ids, years)):
        if y is None or y > origin:
            continue
        counts = timeline.get(pid) or {}
        vec = []
        for t in range(int(y), origin + 1):
            v = counts.get(str(t), counts.get(t, 0))
            vec.append(float(v or 0.0))
        arr = np.asarray(vec, dtype=np.float64)
        s = arr.sum()
        if s > 0:
            arr = arr / s
        # place at indices corresponding to years relative to min_year
        start = int(y) - min_year
        X[i, start : start + len(arr)] = arr
    return X


def _cluster_embedding(
    emb: np.ndarray,
    train_idx: np.ndarray,
    k: int,
    dim: int = EMB_DIM,
    seed: int = 0,
) -> tuple[np.ndarray, object]:
    """
    Fit KMeans on train rows of `emb`. Build a (k, dim) embedding table as the mean of
    train members projected by a PCA fit on train embeddings (dim components).
    Returns (n, dim) features for all rows + fitted KMeans.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    lab_tr = km.fit_predict(emb[train_idx])
    lab_all = km.predict(emb)

    pca_dim = min(dim, emb.shape[1], max(1, train_idx.sum() - 1))
    pca = PCA(n_components=pca_dim, random_state=seed)
    z_tr = pca.fit_transform(emb[train_idx])
    z_all = pca.transform(emb)
    if pca_dim < dim:
        pad = np.zeros((z_all.shape[0], dim - pca_dim), dtype=np.float64)
        z_all = np.hstack([z_all, pad])
        z_tr = np.hstack([z_tr, np.zeros((z_tr.shape[0], dim - pca_dim))])

    table = np.zeros((k, dim), dtype=np.float64)
    for c in range(k):
        m = lab_tr == c
        if m.any():
            table[c] = z_tr[m].mean(axis=0)
    feats = table[lab_all]
    return feats.astype(np.float64), {"kmeans": km, "pca": pca, "table": table, "labels": lab_all}


def standardise_train(
    X: np.ndarray,
    train_mask: np.ndarray,
    names: list[str] | None = None,
) -> tuple[np.ndarray, list[str], dict]:
    """Train-cohort mean/std; NaN → train mean; clip |z|≤20."""
    X = np.asarray(X, dtype=np.float64)
    train = np.asarray(train_mask, dtype=bool)
    if names is None:
        names = [f"f{i}" for i in range(X.shape[1])]
    out = np.zeros_like(X)
    stats: dict = {"standardised": True, "columns": {}, "clipped_to": ABS_SCALE_CAP}
    for j, n in enumerate(names):
        col = X[:, j]
        miss = ~np.isfinite(col)
        observed = train & ~miss
        if observed.sum() < 2 or np.nanstd(col[observed]) < 1e-12:
            mu, sigma = 0.0, 1.0
        else:
            mu = float(np.mean(col[observed]))
            sigma = float(np.std(col[observed]))
            if sigma < 1e-12:
                sigma = 1.0
        filled = np.where(miss, mu, col)
        z = np.clip((filled - mu) / sigma, -ABS_SCALE_CAP, ABS_SCALE_CAP)
        out[:, j] = z
        stats["columns"][n] = {
            "train_mean": mu,
            "train_std": sigma,
            "train_nan_share": float(miss[train].mean()) if train.any() else 0.0,
            "max_abs_after_scale": float(np.max(np.abs(z))),
        }
    stats["max_abs_after_scale"] = float(np.max(np.abs(out))) if out.size else 0.0
    return out, names, stats


def build_keyword_block(
    emb_by_id: dict[str, np.ndarray],
    ids: list[str],
    train_mask: np.ndarray,
    ks: tuple[int, ...] = KEYWORD_KS,
    dim: int = EMB_DIM,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], dict]:
    emb = np.stack([emb_by_id[i] for i in ids]).astype(np.float64)
    train_idx = np.where(np.asarray(train_mask, dtype=bool))[0]
    parts, names, meta = [], [], {"ks": list(ks), "dim": dim}
    for k in ks:
        feats, fit = _cluster_embedding(emb, train_idx, k=k, dim=dim, seed=seed)
        parts.append(feats)
        names.extend([f"kw_k{k}_e{d}" for d in range(dim)])
        meta[f"k{k}"] = {"inertia": float(fit["kmeans"].inertia_), "n_train": int(train_idx.size)}
    X = np.hstack(parts)
    X, names, stats = standardise_train(X, train_mask, names)
    stats["block"] = "keyword"
    stats["fit"] = meta
    return X, names, stats


def build_trajectory_block(
    timeline: dict,
    ids: list[str],
    years: list[int],
    origin: int,
    train_mask: np.ndarray,
    ks: tuple[int, ...] = TRAJ_KS,
    dim: int = EMB_DIM,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], dict]:
    traj = trajectory_matrix(timeline, ids, years, origin)
    train_idx = np.where(np.asarray(train_mask, dtype=bool))[0]
    parts, names, meta = [], [], {"ks": list(ks), "dim": dim, "origin": origin, "width": traj.shape[1]}
    for k in ks:
        feats, fit = _cluster_embedding(traj, train_idx, k=k, dim=dim, seed=seed)
        parts.append(feats)
        names.extend([f"traj_k{k}_e{d}" for d in range(dim)])
        meta[f"k{k}"] = {"inertia": float(fit["kmeans"].inertia_), "n_train": int(train_idx.size)}
    X = np.hstack(parts)
    X, names, stats = standardise_train(X, train_mask, names)
    stats["block"] = "trajectory"
    stats["fit"] = meta
    return X, names, stats


def build_title_abs_block(
    emb_by_id: dict[str, np.ndarray],
    ids: list[str],
    train_mask: np.ndarray,
    pca_dim: int = TITLE_PCA_DIM,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], dict]:
    from sklearn.decomposition import PCA

    emb = np.stack([emb_by_id[i] for i in ids]).astype(np.float64)
    train = np.asarray(train_mask, dtype=bool)
    n_comp = min(pca_dim, emb.shape[1], max(1, int(train.sum()) - 1))
    pca = PCA(n_components=n_comp, random_state=seed)
    z_tr = pca.fit_transform(emb[train])
    z_all = pca.transform(emb)
    if n_comp < pca_dim:
        z_all = np.hstack([z_all, np.zeros((z_all.shape[0], pca_dim - n_comp))])
    names = [f"title_abs_pca{d}" for d in range(pca_dim)]
    X, names, stats = standardise_train(z_all, train_mask, names)
    stats["block"] = "title_abs"
    stats["fit"] = {"pca_dim": n_comp, "explained_variance_sum": float(pca.explained_variance_ratio_.sum())}
    return X, names, stats


def block_width(name: BlockName) -> int:
    if name in ("keyword", "zeros_keyword"):
        return len(KEYWORD_KS) * EMB_DIM
    if name in ("trajectory", "zeros_trajectory"):
        return len(TRAJ_KS) * EMB_DIM
    if name in ("both", "zeros_both"):
        return (len(KEYWORD_KS) + len(TRAJ_KS)) * EMB_DIM
    if name in ("title_abs", "zeros_title_abs"):
        return TITLE_PCA_DIM
    raise ValueError(name)


def build_block(
    name: BlockName,
    *,
    ids: list[str],
    years: list[int],
    train_mask: np.ndarray,
    origin: int,
    timeline: dict | None = None,
    kw_emb: dict[str, np.ndarray] | None = None,
    title_emb: dict[str, np.ndarray] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], dict]:
    if name.startswith("zeros_"):
        w = block_width(name)
        names = [f"zero_{i}" for i in range(w)]
        return np.zeros((len(ids), w), dtype=np.float64), names, {"block": name, "standardised": False}

    if name == "keyword":
        assert kw_emb is not None
        return build_keyword_block(kw_emb, ids, train_mask, seed=seed)
    if name == "trajectory":
        assert timeline is not None
        return build_trajectory_block(timeline, ids, years, origin, train_mask, seed=seed)
    if name == "both":
        assert kw_emb is not None and timeline is not None
        Xk, nk, sk = build_keyword_block(kw_emb, ids, train_mask, seed=seed)
        Xt, nt, st = build_trajectory_block(timeline, ids, years, origin, train_mask, seed=seed)
        stats = {"block": "both", "keyword": sk, "trajectory": st, "standardised": True}
        return np.hstack([Xk, Xt]), nk + nt, stats
    if name == "title_abs":
        assert title_emb is not None
        return build_title_abs_block(title_emb, ids, train_mask, seed=seed)
    raise ValueError(name)


def prepare_caches(subset_path: Path, ids: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Build/load keyword and title+abstract embedding maps for the given id order."""
    fields = load_subset_fields(subset_path)
    kw_texts = [fields.get(i, {}).get("keywords_text", "") or "" for i in ids]
    title_texts = []
    n_empty_kw = n_empty_ta = 0
    for i in ids:
        f = fields.get(i, {})
        kw = f.get("keywords_text", "") or ""
        if not kw:
            n_empty_kw += 1
        title = f.get("title", "") or ""
        abstract = f.get("abstract", "") or ""
        ta = (title + " " + abstract).strip()
        if not ta:
            n_empty_ta += 1
            ta = ""
        title_texts.append(ta)
    kw = encode_texts(ids, kw_texts, "keyword_emb")
    ta = encode_texts(ids, title_texts, "title_abs_emb")
    kw_by = {i: kw[n] for n, i in enumerate(ids)}
    ta_by = {i: ta[n] for n, i in enumerate(ids)}
    meta = {"n_ids": len(ids), "n_empty_keyword": n_empty_kw, "n_empty_title_abs": n_empty_ta}
    return kw_by, ta_by, meta


# Module-level caches filled once per process for GNN apply.
_KW_EMB: dict[str, np.ndarray] | None = None
_TITLE_EMB: dict[str, np.ndarray] | None = None
_TIMELINE: dict | None = None
_CACHE_META: dict | None = None


def _load_emb_maps_from_disk(cache_stem: str) -> dict[str, np.ndarray]:
    """Merge every on-disk cache for stem into an id→vector map (legacy + hashed caches)."""
    out: dict[str, np.ndarray] = {}
    legacy_ids = STYLE / f"{cache_stem}_ids.json"
    legacy_emb = STYLE / f"{cache_stem}.npy"
    if cache_stem == "keyword_emb" and legacy_ids.is_file() and legacy_emb.is_file():
        ids = json.loads(legacy_ids.read_text(encoding="utf-8"))
        emb = np.load(legacy_emb).astype(np.float32)
        for i, v in zip(ids, emb):
            out[i] = v
    _ensure_cache()
    for ids_path in CACHE.glob(f"{cache_stem}_*_ids.json"):
        tag = ids_path.name[len(cache_stem) + 1 : -len("_ids.json")]
        emb_path = CACHE / f"{cache_stem}_{tag}.npy"
        if not emb_path.is_file():
            continue
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        emb = np.load(emb_path).astype(np.float32)
        for i, v in zip(ids, emb):
            out[i] = v
    return out


def ensure_global_caches(cfg: dict) -> dict:
    """Load subset embeddings + timeline once; reuse on-disk caches; encode only missing ids."""
    global _KW_EMB, _TITLE_EMB, _TIMELINE, _CACHE_META
    if _KW_EMB is not None and _TITLE_EMB is not None and _TIMELINE is not None:
        return _CACHE_META or {}
    subset = Path(cfg["data"]["subset"])
    if not subset.is_absolute():
        subset = ROOT / subset
    timeline_path = Path(cfg["data"]["timeline"])
    if not timeline_path.is_absolute():
        timeline_path = ROOT / timeline_path
    fields = load_subset_fields(subset)
    ids = list(fields.keys())
    kw_map = _load_emb_maps_from_disk("keyword_emb")
    ta_map = _load_emb_maps_from_disk("title_abs_emb")
    missing_kw = [i for i in ids if i not in kw_map]
    missing_ta = [i for i in ids if i not in ta_map]
    if missing_kw:
        texts = [fields[i].get("keywords_text", "") or "" for i in missing_kw]
        emb = encode_texts(missing_kw, texts, "keyword_emb")
        for i, v in zip(missing_kw, emb):
            kw_map[i] = v
    if missing_ta:
        texts = []
        for i in missing_ta:
            f = fields[i]
            texts.append(((f.get("title") or "") + " " + (f.get("abstract") or "")).strip())
        emb = encode_texts(missing_ta, texts, "title_abs_emb")
        for i, v in zip(missing_ta, emb):
            ta_map[i] = v
    _KW_EMB, _TITLE_EMB = kw_map, ta_map
    _TIMELINE = json.loads(timeline_path.read_text(encoding="utf-8"))
    _CACHE_META = {
        "n_ids": len(ids),
        "n_keyword_cached": len(kw_map),
        "n_title_abs_cached": len(ta_map),
        "n_encoded_keyword_missing": len(missing_kw),
        "n_encoded_title_abs_missing": len(missing_ta),
    }
    print("embed global cache", _CACHE_META)
    return _CACHE_META


def apply_embed_block_to_graph(
    data,
    gidx: dict,
    block: BlockName,
    origin: int,
    cfg: dict,
    train_mask=None,
    seed: int = 0,
) -> tuple[list[str], dict]:
    """
    Concatenate a prepared embed block onto data['paper'].x (in place).
    Clusterers/PCA fit on train_mask papers only.
    """
    import torch

    ensure_global_caches(cfg)
    assert _KW_EMB is not None and _TITLE_EMB is not None and _TIMELINE is not None

    global_idx = data["paper"].global_idx.cpu().numpy()
    ids = [gidx["paper_ids"][int(i)] for i in global_idx]
    years = data["paper"].year.cpu().numpy().astype(int).tolist()
    if train_mask is None:
        tm = data["paper"].train_mask
        train_mask = tm.cpu().numpy() if torch.is_tensor(tm) else np.asarray(tm)
    elif torch.is_tensor(train_mask):
        train_mask = train_mask.cpu().numpy()

    # papers missing from embedding maps get a zero vector of the right MiniLM width
    dim = next(iter(_KW_EMB.values())).shape[0]
    zero = np.zeros(dim, dtype=np.float32)
    kw_local = {i: _KW_EMB.get(i, zero) for i in ids}
    ta_local = {i: _TITLE_EMB.get(i, zero) for i in ids}

    X, names, stats = build_block(
        block,
        ids=ids,
        years=years,
        train_mask=np.asarray(train_mask, dtype=bool),
        origin=origin,
        timeline=_TIMELINE,
        kw_emb=kw_local,
        title_emb=ta_local,
        seed=seed,
    )
    extra = torch.from_numpy(X.astype(np.float32))
    data["paper"].x = torch.cat([data["paper"].x, extra.to(data["paper"].x.device)], dim=1)
    stats = dict(stats)
    stats["n_extra"] = len(names)
    stats["origin"] = origin
    return names, stats
