import React from "react";
import { PREDICTION } from "@/constants/testIds";
import { Target, Crosshair } from "lucide-react";

const MetricCard = ({ label, value, sub, icon: Icon, testId, unit }) => (
    <div className="bg-card p-5 flex flex-col justify-between min-h-[128px] relative overflow-hidden">
        <div className="flex items-center justify-between">
            <span className="overline">{label}</span>
            <Icon
                className="w-3.5 h-3.5 text-muted-foreground"
                strokeWidth={1.75}
            />
        </div>
        <div className="mt-3">
            <span
                data-testid={testId}
                className="font-mono text-2xl md:text-3xl tracking-tight text-foreground"
            >
                {value}
            </span>
            {unit && (
                <span className="ml-2 font-mono text-sm text-muted-foreground">
                    {unit}
                </span>
            )}
        </div>
        {sub && (
            <div className="mt-1 text-xs text-muted-foreground">{sub}</div>
        )}
    </div>
);

const fmt = (n, digits = 3) =>
    typeof n === "number" && Number.isFinite(n) ? n.toFixed(digits) : "—";

function fmtMeanStd(block, nSeeds) {
    if (!block || !Number.isFinite(Number(block.mean))) return "—";
    const mean = Number(block.mean).toFixed(4);
    if (!nSeeds || nSeeds <= 1 || !Number(block.std)) return mean;
    return `${mean} ± ${Number(block.std).toFixed(4)}`;
}

/**
 * @param {{
 *   metrics: {
 *     mae: number,
 *     r2: number,
 *     n: number,
 *     classifier_auc?: number,
 *     classifier_f1?: number,
 *   },
 *   modelLabel: string,
 *   detail?: string,
 *   trackA?: { nSeeds: number, auc?: {mean: number, std: number}, rmsle?: {mean: number, std: number} } | null,
 * }} props
 */
export const MetricCards = ({ metrics, modelLabel, detail, trackA }) => {
    const nSeeds = trackA?.nSeeds || 0;
    const seedLine =
        nSeeds > 1
            ? `Five-seed mean · Track A · ${modelLabel}`
            : `Single run · Track A · ${modelLabel}`;
    return (
        <div className="space-y-2">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-px bg-border border border-border rounded-md overflow-hidden">
                <MetricCard
                    label="Classifier AUC"
                    value={fmtMeanStd(trackA?.auc, nSeeds)}
                    unit={nSeeds > 1 ? `(${nSeeds} seeds)` : nSeeds === 1 ? "(1 run)" : undefined}
                    sub={seedLine}
                    icon={Crosshair}
                    testId={PREDICTION.metricAuc}
                />
                <MetricCard
                    label="RMSLE"
                    value={fmtMeanStd(trackA?.rmsle, nSeeds)}
                    unit={nSeeds > 1 ? `(${nSeeds} seeds)` : nSeeds === 1 ? "(1 run)" : undefined}
                    sub={seedLine}
                    icon={Target}
                    testId={PREDICTION.metricMae}
                />
            </div>
            <div className="flex flex-wrap gap-x-6 gap-y-1 px-1 text-xs text-muted-foreground font-mono">
                <span data-testid={PREDICTION.metricR2}>
                    Seed 0 R² {fmt(metrics.r2, 3)}
                </span>
                <span data-testid={PREDICTION.metricValidation}>
                    Validation set {Number(metrics.n || 0).toLocaleString("en-US")} papers
                </span>
                {detail ? <span>{detail}</span> : null}
            </div>
        </div>
    );
};
