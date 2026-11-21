# Snapshots 2015–2019

Built with the existing builder (no Neo4j):

```bash
python scripts/07_build_snapshots.py --config configs/cdchgn_style/stage1.yaml --years 2015 2016 2017 2018 2019
```

Cached under `data/snapshots/<T>/` (`graph.pt`, `sidecar.json`). Gitignored with the rest of `data/`.

| T | papers | authors | cites | writes | train | val |
|---|---:|---:|---:|---:|---:|---:|
| 2015 | 44,003 | 65,330 | 98,508 | 117,804 | 34,717 | 9,286 |
| 2016 | 47,979 | 71,797 | 114,223 | 131,245 | 39,217 | 8,762 |
| 2017 | 51,774 | 77,924 | 129,532 | 144,215 | 44,003 | 7,771 |
| 2018 | 55,679 | 84,283 | 145,705 | 157,843 | 47,979 | 7,700 |
| 2019 | 59,946 | 91,553 | 162,935 | 173,131 | 51,774 | 8,172 |

Used by Stage 4 Track B baselines (`configs/cdchgn_style/stage4_baselines.yaml`).
