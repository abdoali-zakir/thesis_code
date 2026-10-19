import React from "react";
import { PREDICTION } from "@/constants/testIds";

/** UI toggle keys (map to backend model ids in lib/api.js). */
export const MODEL_OPTIONS = [
    {
        key: "rf",
        label: "Baseline · Random Forest",
        description:
            "Two-stage tabular baseline (classify will-gain + regress magnitude). Features from true citation timelines.",
    },
    {
        key: "gnn",
        label: "GraphSAGE · GNN",
        description:
            "Two-stage heterogeneous GraphSAGE over papers/authors. Shared encoder, classify + masked magnitude heads.",
    },
];

/**
 * Segmented control for switching between models.
 * @param {{ value: 'rf'|'gnn', onChange: (k: 'rf'|'gnn') => void }} props
 */
export const ModelToggle = ({ value, onChange }) => {
    return (
        <div
            data-testid={PREDICTION.modelToggle}
            className="inline-flex border border-border rounded-md bg-card p-0.5"
            role="tablist"
            aria-label="Prediction model"
        >
            {MODEL_OPTIONS.map((m) => {
                const active = value === m.key;
                const testId =
                    m.key === "rf"
                        ? PREDICTION.modelOptionRf
                        : PREDICTION.modelOptionGnn;
                return (
                    <button
                        key={m.key}
                        data-testid={testId}
                        role="tab"
                        aria-selected={active}
                        type="button"
                        onClick={() => onChange(m.key)}
                        className={`px-3.5 py-2 text-xs font-medium rounded-sm transition-colors font-mono uppercase tracking-[0.14em] ${
                            active
                                ? "bg-teal text-primary-foreground"
                                : "text-muted-foreground hover:text-foreground"
                        }`}
                    >
                        {m.key === "rf" ? "Random Forest" : "GraphSAGE GNN"}
                    </button>
                );
            })}
        </div>
    );
};
