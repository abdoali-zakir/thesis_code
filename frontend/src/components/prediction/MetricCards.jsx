import React from "react";
import { PREDICTION } from "@/constants/testIds";
import { Target, Activity, Crosshair, Percent } from "lucide-react";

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
                className="font-mono text-4xl md:text-5xl tracking-tighter text-foreground"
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
 * }} props
 */
export const MetricCards = ({ metrics, modelLabel, detail }) => {
    return (
        <div className="space-y-2">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-px bg-border border border-border rounded-md overflow-hidden">
                <MetricCard
                    label="Classifier AUC"
                    value={fmt(metrics.classifier_auc, 3)}
                    sub={`Will-gain ranking · ${modelLabel} · full val`}
                    icon={Crosshair}
                    testId={PREDICTION.metricAuc}
                />
                <MetricCard
                    label="Classifier F1"
                    value={fmt(metrics.classifier_f1, 3)}
                    sub="Will-gain classification · full val"
                    icon={Percent}
                    testId={PREDICTION.metricF1}
                />
                <MetricCard
                    label="MAE"
                    value={fmt(metrics.mae, 2)}
                    unit="citations"
                    sub={`Growth magnitude · ${modelLabel}`}
                    icon={Target}
                    testId={PREDICTION.metricMae}
                />
            </div>
            <div className="flex flex-wrap gap-x-6 gap-y-1 px-1 text-xs text-muted-foreground font-mono">
                <span data-testid={PREDICTION.metricR2}>
                    R² {fmt(metrics.r2, 3)}
                </span>
                <span data-testid={PREDICTION.metricValidation}>
                    Validation set {Number(metrics.n || 0).toLocaleString("en-US")} papers
                </span>
                {detail ? <span>{detail}</span> : null}
            </div>
        </div>
    );
};
