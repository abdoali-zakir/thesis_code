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

const ran = ablation.rows || [];
const descoped = (ablation.descoped || []).map((row) => ({
    ...row,
    cohort: "—",
    parent: "—",
    mean_delta: null,
    std_delta: null,
}));

function rowsFor(id) {
    return [...ran, ...descoped].filter((row) => row.roadmap_id === id);
}

export default function Ablation() {
    const stages = ablation.roadmap || [];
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
                    reproduction of CDCHGN. Rows follow the four stages of the Thesis B
                    roadmap. Primary metric is AUC. A comparison is accepted when the mean
                    of the five paired seed deltas exceeds their standard deviation. No
                    model is trained on this page.
                </p>
            </div>

            {stages.map((stage) => (
                <section key={stage.id} className="space-y-3">
                    <div>
                        <h2 className="font-heading text-lg font-semibold tracking-tight">
                            {stage.id}. {stage.title}
                        </h2>
                        {stage.note ? (
                            <p className="mt-1 text-sm text-muted-foreground max-w-3xl">
                                {stage.note}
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
                                    <th className="px-4 py-3 font-medium">AUC delta</th>
                                    <th className="px-4 py-3 font-medium">Status</th>
                                    <th className="px-4 py-3 font-medium">AUC age 1</th>
                                    <th className="px-4 py-3 font-medium">AUC age 2</th>
                                </tr>
                            </thead>
                            <tbody>
                                {rowsFor(stage.id).map((row) => (
                                    <tr
                                        key={`${stage.id}-${row.cohort}-${row.stage}-${row.parent}`}
                                        className="border-b border-border last:border-0"
                                    >
                                        <td className="px-4 py-3 font-mono text-xs">{row.stage}</td>
                                        <td className="px-4 py-3">{row.cohort}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{row.parent}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{fmtDelta(row)}</td>
                                        <td className="px-4 py-3">{row.display_status}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{fmtMeanStd(row.auc_age_1y)}</td>
                                        <td className="px-4 py-3 font-mono text-xs">{fmtMeanStd(row.auc_age_2y)}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </section>
            ))}
        </div>
    );
}
