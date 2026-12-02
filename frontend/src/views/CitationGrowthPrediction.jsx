import React, { useMemo, useState } from "react";
import { PREDICTION } from "@/constants/testIds";
import {
    ModelToggle,
    MODEL_OPTIONS,
} from "@/components/prediction/ModelToggle";
import { MetricCards } from "@/components/prediction/MetricCards";
import { ScatterPlot } from "@/components/prediction/ScatterPlot";
import { PredictionTable } from "@/components/prediction/PredictionTable";
import { MethodologyNote } from "@/components/prediction/MethodologyNote";
import { SkeletonKPIGrid } from "@/components/common/LoadingSkeleton";
import { EmptyState } from "@/components/common/EmptyState";
import { api, MODEL_API_IDS } from "@/lib/api";
import ablation from "@/ablationData.json";
import keywordProbe from "@/keywordProbe.json";
import { adaptMetrics, adaptPredictionPoints } from "@/lib/adapters";
import { useApi } from "@/hooks/useApi";

export default function CitationGrowthPrediction() {
    const [model, setModel] = useState("gnn");
    const [yearRange, setYearRange] = useState([2018, 2025]);
    const { data: catalog } = useApi(async () => api.listModels(), []);
    const extraModels = useMemo(
        () =>
            (catalog || [])
                .filter((m) => m.id !== "baseline_stageBC" && m.id !== "gnn")
                .map((m) => ({
                    key: m.id,
                    label: m.label,
                    shortLabel: m.short_label || m.label,
                    description: m.note || m.label,
                    cohort: m.cohort || "",
                    protocol: m.protocol || "",
                })),
        [catalog],
    );

    const { data, loading, error } = useApi(async (signal) => {
        const [metricsRaw, predsRaw] = await Promise.all([
            api.modelMetrics(model, { signal }),
            api.modelPredictions(model, 300, { signal }),
        ]);
        return {
            metrics: adaptMetrics(metricsRaw),
            points: adaptPredictionPoints(predsRaw),
        };
    }, [model]);

    const modelMeta = useMemo(
        () =>
            MODEL_OPTIONS.find((m) => m.key === model) ||
            extraModels.find((m) => m.key === model),
        [model, extraModels],
    );
    const isExtra = model !== "rf" && model !== "gnn";
    const trackA = useMemo(() => {
        const id = MODEL_API_IDS[model] || model;
        const rec = ablation.models?.track_a?.[id] || keywordProbe.track_a?.[id];
        if (!rec?.strata?.all) return null;
        return {
            nSeeds: rec.n_seeds,
            auc: rec.strata.all.auc,
            rmsle: rec.strata.all.rmsle,
        };
    }, [model]);

    const availableYearBounds = useMemo(() => {
        const pts = data?.points || [];
        if (!pts.length) return [2018, 2025];
        const yrs = pts.map((p) => p.year).filter((y) => y != null);
        if (!yrs.length) return [2018, 2025];
        return [Math.min(...yrs), Math.max(...yrs)];
    }, [data]);

    return (
        <div
            data-testid={PREDICTION.view}
            className="max-w-[1400px] mx-auto px-4 md:px-8 py-6 md:py-8 space-y-6 md:space-y-8"
        >
            {/* Header */}
            <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
                <div>
                    <div className="overline mb-2">View · 02</div>
                    <h1 className="font-heading text-2xl md:text-3xl font-semibold tracking-tight">
                        Citation Growth Prediction
                    </h1>
                    <p className="mt-1 text-sm text-muted-foreground max-w-2xl">
                        Predicting one-year forward citation growth per paper.
                        Baseline (LightGBM, tabular features) vs GraphSAGE
                        (inductive GNN over the DBLP citation graph).
                    </p>
                </div>
                <ModelToggle
                    value={model}
                    onChange={setModel}
                    extraModels={extraModels}
                />
            </div>

            {/* Model description strip */}
            <div className="surface rounded-md px-4 py-3 flex items-start gap-4">
                <span
                    className="mt-0.5 shrink-0 font-mono text-[10.5px] uppercase tracking-[0.18em] text-teal border teal-border px-2 py-1"
                    style={{
                        background: "hsl(var(--teal-muted))",
                    }}
                >
                    {model === "rf"
                        ? "MODEL · LIGHTGBM"
                        : model === "gnn"
                          ? "MODEL · GNN"
                          : "CDCHGN-STYLE"}
                </span>
                <p className="text-sm text-foreground/90 leading-relaxed">
                    {modelMeta?.description}
                </p>
            </div>

            {error ? (
                <EmptyState
                    title="backend unavailable"
                    description={error}
                />
            ) : (
                <>
                    {/* Metric cards */}
                    {loading || !data ? (
                        <SkeletonKPIGrid count={3} />
                    ) : (
                        <MetricCards
                            metrics={data.metrics}
                            modelLabel={modelMeta?.label ?? ""}
                            detail={
                                isExtra && modelMeta
                                    ? `${modelMeta.cohort}. ${modelMeta.protocol}`
                                    : undefined
                            }
                            trackA={trackA}
                        />
                    )}

                    {/* Scatter plot */}
                    {loading || !data ? (
                        <div className="surface rounded-md p-4 space-y-3">
                            <div className="skeleton h-3 w-40" />
                            <div className="skeleton h-[420px] w-full" />
                        </div>
                    ) : (
                        <ScatterPlot
                            points={data.points}
                            modelLabel={modelMeta?.label ?? ""}
                            modelKey={model}
                        />
                    )}

                    {/* Methodology */}
                    <MethodologyNote model={isExtra ? modelMeta : null} />

                    {/* Table */}
                    {loading || !data ? (
                        <div className="surface rounded-md p-4 space-y-3">
                            <div className="skeleton h-3 w-52" />
                            <div className="skeleton h-8 w-full" />
                            {[...Array(6)].map((_, i) => (
                                <div key={i} className="skeleton h-6 w-full" />
                            ))}
                        </div>
                    ) : (
                        <PredictionTable
                            points={data.points}
                            yearRange={yearRange}
                            onYearRangeChange={setYearRange}
                            availableYearBounds={availableYearBounds}
                        />
                    )}
                </>
            )}
        </div>
    );
}
