import React, { useState } from "react";
import { PREDICTION } from "@/constants/testIds";
import { Info, ChevronDown } from "lucide-react";

const methodologyNote = {
    holdoutStart: "2025-01-01",
    holdoutEnd: "2025-12-31",
    featureCutoff: "2024-12-31",
    validationPapers: 12885,
    gnnEpochs: 80,
    text: "Genuine time-holdout evaluation: all features (paper age, venue, author counts, true citation timeline through 2024) are known as of 2024-12-31. Models predict citation growth accrued during 2025. Train years ≤ 2022; validation years 2023–2024. GraphSAGE trains up to 80 epochs and restores the best validation-AUC checkpoint; baseline Stage B/C uses 200 estimators. KPI cards are Track A AUC and RMSLE from the ablation record. The scatter plot and table are seed 0 predictions, a mixed sample (~70% lowest error, ~30% highest error) for readability.",
    protocol:
        "Thesis B rows are validation-selected single runs; Thesis C rows use tuning-slice checkpoints and five-seed means.",
};

export const MethodologyNote = ({ model }) => {
    const [open, setOpen] = useState(false);

    return (
        <div
            data-testid={PREDICTION.methodologyNote}
            className="surface rounded-md"
        >
            <button
                type="button"
                onClick={() => setOpen((o) => !o)}
                className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-accent/40 transition-colors"
                aria-expanded={open}
            >
                <div className="flex items-center gap-3 min-w-0">
                    <div className="w-7 h-7 border border-teal grid place-items-center shrink-0">
                        <Info
                            className="w-3.5 h-3.5 text-teal"
                            strokeWidth={2}
                        />
                    </div>
                    <div className="min-w-0">
                        <div className="overline">Methodology</div>
                        <div className="text-sm font-medium truncate">
                            Time-holdout evaluation · features cutoff{" "}
                            {methodologyNote.featureCutoff}
                        </div>
                    </div>
                </div>
                <ChevronDown
                    className={`w-4 h-4 text-muted-foreground transition-transform ${
                        open ? "rotate-180" : ""
                    }`}
                    strokeWidth={1.75}
                />
            </button>

            {open && (
                <div className="border-t border-border p-5 space-y-4 animate-fade-in">
                    <p className="text-sm text-foreground/90 leading-relaxed">
                        {methodologyNote.text}
                    </p>
                    <p className="text-sm text-foreground/90 leading-relaxed">
                        {methodologyNote.protocol}
                    </p>
                    {model ? (
                        <p className="text-sm text-foreground/90 leading-relaxed">
                            These extra models are CDCHGN-style reimplementations
                            on this DBLP subset, not a reproduction of CDCHGN.{" "}
                            {model.label} uses {model.cohort}. Protocol:{" "}
                            {model.protocol}.
                        </p>
                    ) : null}

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-px border border-border rounded-md overflow-hidden bg-border">
                        <MethodBox
                            label="Feature cutoff"
                            value={methodologyNote.featureCutoff}
                        />
                        <MethodBox
                            label="Prediction window"
                            value={`${methodologyNote.holdoutStart} → ${methodologyNote.holdoutEnd}`}
                        />
                        <MethodBox
                            label="Validation papers"
                            value={methodologyNote.validationPapers.toLocaleString(
                                "en-US",
                            )}
                        />
                    </div>

                    <div className="text-xs text-muted-foreground border-t border-border pt-3 leading-relaxed">
                        <span className="font-mono uppercase tracking-[0.18em] mr-2">
                            leakage check
                        </span>
                        No citation counts after{" "}
                        {methodologyNote.featureCutoff} enter features. Graph
                        CITES edges used by the GNN are restricted to citers
                        with year ≤ 2024. GNN training: up to{" "}
                        {methodologyNote.gnnEpochs} epochs (best val-AUC
                        checkpoint restored).
                    </div>
                </div>
            )}
        </div>
    );
};

const MethodBox = ({ label, value }) => (
    <div className="bg-card p-4">
        <div className="overline mb-1">{label}</div>
        <div className="font-mono text-sm text-foreground">{value}</div>
    </div>
);
