import React from "react";
import ablation from "@/ablationData.json";

function fmtNum(n, digits = 4) {
    const v = Number(n);
    if (!Number.isFinite(v)) return "—";
    return v.toFixed(digits);
}

function fmtMeanStd(block) {
    if (block == null) return "—";
    if (typeof block === "number") return fmtNum(block);
    if (block.mean == null || !Number.isFinite(Number(block.mean))) return "—";
    if (!block.std) return fmtNum(block.mean);
    return `${fmtNum(block.mean)} ± ${fmtNum(block.std)}`;
}

function fmtDelta(row) {
    if (row.mean_delta == null || !Number.isFinite(Number(row.mean_delta))) return "—";
    const signed = `${Number(row.mean_delta) >= 0 ? "+" : ""}${fmtNum(row.mean_delta)}`;
    if (row.std_delta == null) return `${signed} (seed-0 bootstrap)`;
    return `${signed} ± ${fmtNum(row.std_delta)}`;
}

const COHORT_LABEL = {
    track_a: "Track A (2023–24 papers)",
    track_a_mature: "Mature holdout (2018–21)",
    track_b: "Track B (Stage 4)",
};

// Rows come from docs/results/ablation.json. Groups are assigned from the model name.
const GROUPS = [
    {
        id: "1",
        title: "Stage 1: yearly snapshots",
        note: "Multi-snapshot pooling and concatenation against the single-snapshot GraphSAGE parent.",
        stages: ["stage1_pooled", "stage1_concat"],
    },
    {
        id: "2a",
        title: "Stage 2a: centrality change",
        note: "Degree and author centrality change, as a tabular probe and inside the GNN.",
        stages: ["stage2a_degree", "stage2a_single", "stage2a_sage_cites"],
    },
    {
        id: "2",
        title: "Stage 2: clusters and text",
        note: "Keyword clustering ran as a tabular probe only. Trajectory, title and abstract blocks were tested on LightGBM and on SAGE.",
        stages: [
            "tabemb_keyword", "tabemb_trajectory", "tabemb_both", "tabemb_title_abs",
            "emb_kw_sage", "emb_traj_sage", "emb_both_sage", "emb_title_sage",
            "keyword clustering",
        ],
    },
    {
        id: "3",
        title: "Stage 3: recency",
        note: "Weighted-mean recency decay, and GATv2 with a learned alpha or Time2Vec against a root-skip control.",
        stages: [
            "stage3_recency", "gat_recency_alpha", "gat_recency_t2v", "gat_recency_control",
            "recency attention (hetero / author edges)",
        ],
    },
    {
        id: "C",
        title: "Controls and baselines",
        note: "Paper–paper SAGE (no author edges), GCN, GAT, and the tabular baseline against the GNN parents.",
        stages: ["sage_cites", "gcn", "gat", "lag_lightgbm", "stage1_single_clean"],
    },
    {
        id: "4",
        title: "Stage 4: five horizons",
        note: "Five-output head on Track B, scored on RMSLE against the multi-output lag LightGBM. Delta is parent RMSLE minus child RMSLE.",
        stages: ["stage4_gnn", "stage4_gnn_pooled"],
        status: "Built",
    },
];

const OUTCOME_LABEL = {
    improved: "Tested: improved",
    worse: "Tested: worse",
    "no difference": "Tested: no difference",
};

function rowStatus(row) {
    if (row.stage === "keyword clustering") return "Tabular probe only";
    if (row.status === "descoped") return "Descoped";
    if (row.outcome && OUTCOME_LABEL[row.outcome]) return OUTCOME_LABEL[row.outcome];
    return "Built";
}

const COHORT_ORDER = ["track_a", "track_a_mature", "track_b", "—"];

const allRows = [
    ...(ablation.rows || []),
    ...(ablation.descoped || []).map((row) => ({ ...row, cohort: "—", parent: "—", mean_delta: null, std_delta: null })),
];

function rowsFor(group) {
    return allRows
        .filter((row) => group.stages.includes(row.stage))
        .sort((a, b) => {
            const sa = group.stages.indexOf(a.stage);
            const sb = group.stages.indexOf(b.stage);
            if (sa !== sb) return sa - sb;
            return COHORT_ORDER.indexOf(a.cohort) - COHORT_ORDER.indexOf(b.cohort);
        });
}

export default function Ablation() {
    return (
        <div
            data-testid="ablation-view"
            className="max-w-[1400px] mx-auto px-4 md:px-8 py-6 md:py-8 space-y-8"
        >
            <div>
                <div className="overline mb-2">View · 03</div>
                <h1 className="font-heading text-2xl md:text-3xl font-semibold tracking-tight">
                    Ablation
                </h1>
                <p className="mt-1 text-sm text-muted-foreground max-w-3xl">
                    Static record of the CDCHGN-style stages on this DBLP subset, not a
                    reproduction of CDCHGN. Primary metric is AUC (RMSLE for Stage 4). Each
                    row is a paired comparison against its parent over five seeds, shown as
                    mean ± standard deviation of the paired delta. A change is
                    <em> improved</em> or <em>worse</em> when the mean exceeds the standard
                    deviation in that direction, and <em>no difference</em> otherwise. No
                    model is trained on this page.
                </p>
            </div>

            {GROUPS.map((group) => (
                <section key={group.id} data-testid={`ablation-stage-${group.id}`} className="space-y-3">
                    <div>
                        <h2 className="font-heading text-lg font-semibold tracking-tight">
                            {group.title}
                            {group.status ? (
                                <span className="ml-3 text-xs font-mono px-2 py-0.5 rounded border border-border">
                                    {group.status}
                                </span>
                            ) : null}
                        </h2>
                        {group.note ? (
                            <p className="mt-1 text-sm text-muted-foreground max-w-3xl">
                                {group.note}
                            </p>
                        ) : null}
                    </div>
                    <div className="surface rounded-md overflow-x-auto">
                        <table className="w-full text-sm">
                            <thead>
                                <tr className="text-left text-muted-foreground border-b border-border">
                                    <th className="px-4 py-3 font-medium">Model</th>
                                    <th className="px-4 py-3 font-medium">Cohort</th>
                                    <th className="px-4 py-3 font-medium">Parent</th>
                                    <th className="px-4 py-3 font-medium">Paired delta (mean ± std)</th>
                                    <th className="px-4 py-3 font-medium">Status</th>
                                    <th className="px-4 py-3 font-medium">AUC age 1</th>
                                    <th className="px-4 py-3 font-medium">AUC age 2</th>
                                </tr>
                            </thead>
                            <tbody>
                                {rowsFor(group).map((row) => (
                                    <tr
                                        key={`${group.id}-${row.cohort}-${row.stage}-${row.parent}`}
                                        className="border-b border-border last:border-0"
                                    >
                                        <td className="px-4 py-3 font-mono text-xs">{row.stage}</td>
                                        <td className="px-4 py-3">{COHORT_LABEL[row.cohort] || row.cohort}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{row.parent}</td>
                                        <td className="px-4 py-3 font-mono text-xs">
                                            {fmtDelta(row)}
                                            {row.metric === "rmsle" ? " RMSLE" : row.mean_delta != null ? " AUC" : ""}
                                        </td>
                                        <td className="px-4 py-3">{rowStatus(row)}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{fmtMeanStd(row.auc_age_1y)}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{fmtMeanStd(row.auc_age_2y)}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                    {group.id === "2" ? (
                        <p className="text-xs text-muted-foreground max-w-3xl">
                            Keyword clustering as a graph stage was not run. A tabular MiniLM + KMeans
                            probe (k = 20 and 50) added to lag LightGBM showed no difference.
                        </p>
                    ) : null}
                </section>
            ))}
        </div>
    );
}
