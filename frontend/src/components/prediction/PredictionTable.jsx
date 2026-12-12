import React, { useMemo, useState } from "react";
import { PREDICTION } from "@/constants/testIds";
import { ArrowUp, ArrowDown, ArrowUpDown } from "lucide-react";
import { Slider } from "@/components/ui/slider";

const COLS = [
    { key: "title", label: "Title", sortable: true, align: "left", w: "flex-1" },
    { key: "year", label: "Year", sortable: true, align: "right", w: "w-16" },
    {
        key: "venue",
        label: "Venue",
        sortable: true,
        align: "left",
        w: "w-24",
    },
    {
        key: "predicted",
        label: "Predicted",
        sortable: true,
        align: "right",
        w: "w-24",
    },
    {
        key: "actual",
        label: "Actual",
        sortable: true,
        align: "right",
        w: "w-24",
    },
    {
        key: "error",
        label: "Error",
        sortable: true,
        align: "right",
        w: "w-24",
    },
];

/**
 * @param {{ points: any[], yearRange: [number, number], onYearRangeChange: (r:[number,number]) => void, availableYearBounds: [number,number] }} props
 */
export const PredictionTable = ({
    points,
    yearRange,
    onYearRangeChange,
    availableYearBounds,
}) => {
    const [sort, setSort] = useState({ key: "error", dir: "desc" });

    const rows = useMemo(() => {
        const withError = points
            .filter(
                (p) =>
                    p.year >= yearRange[0] && p.year <= yearRange[1],
            )
            .map((p) => ({ ...p, error: p.predicted - p.actual }));

        const { key, dir } = sort;
        const mul = dir === "asc" ? 1 : -1;
        withError.sort((a, b) => {
            const va = a[key];
            const vb = b[key];
            if (key === "error") return (Math.abs(vb) - Math.abs(va)) * -mul;
            if (typeof va === "string")
                return va.localeCompare(vb) * mul;
            return (va - vb) * mul;
        });
        return withError;
    }, [points, sort, yearRange]);

    const toggleSort = (key) => {
        setSort((s) =>
            s.key === key
                ? { key, dir: s.dir === "asc" ? "desc" : "asc" }
                : { key, dir: "desc" },
        );
    };

    return (
        <div
            data-testid={PREDICTION.predictionTable}
            className="surface rounded-md overflow-hidden"
        >
            {/* Filter bar */}
            <div className="px-4 py-3.5 border-b border-border flex flex-col md:flex-row md:items-center gap-4 md:gap-6">
                <div className="flex flex-col">
                    <span className="overline">Seed 0 predictions</span>
                    <span className="font-mono text-lg leading-tight">
                        {rows.length.toLocaleString("en-US")}
                    </span>
                </div>
                <div className="hidden md:block w-px h-8 bg-border" />
                <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between mb-2">
                        <span className="overline">Year range</span>
                        <span className="font-mono text-xs text-foreground">
                            {yearRange[0]} → {yearRange[1]}
                        </span>
                    </div>
                    <Slider
                        data-testid={PREDICTION.yearSlider}
                        value={yearRange}
                        onValueChange={(v) =>
                            onYearRangeChange([v[0], v[1]])
                        }
                        min={availableYearBounds[0]}
                        max={availableYearBounds[1]}
                        step={1}
                        minStepsBetweenThumbs={0}
                        className="max-w-md"
                    />
                </div>
            </div>

            {/* Header */}
            <div className="hidden md:flex items-center px-4 py-2.5 border-b border-border bg-muted/40">
                {COLS.map((c) => (
                    <button
                        key={c.key}
                        data-testid={PREDICTION.sortableHeader(c.key)}
                        type="button"
                        onClick={() => c.sortable && toggleSort(c.key)}
                        className={`overline flex items-center gap-1 hover:text-foreground transition-colors ${
                            c.align === "right"
                                ? "justify-end"
                                : "justify-start"
                        } ${c.w} ${c.align === "right" ? "text-right" : ""}`}
                    >
                        {c.label}
                        {c.sortable && (
                            <span className="opacity-60">
                                {sort.key === c.key ? (
                                    sort.dir === "asc" ? (
                                        <ArrowUp className="w-3 h-3 text-teal" />
                                    ) : (
                                        <ArrowDown className="w-3 h-3 text-teal" />
                                    )
                                ) : (
                                    <ArrowUpDown className="w-3 h-3" />
                                )}
                            </span>
                        )}
                    </button>
                ))}
            </div>

            {/* Rows */}
            <div className="max-h-[520px] overflow-y-auto">
                {rows.length === 0 ? (
                    <div className="p-8 text-center">
                        <div className="overline">
                            no papers in selected year range
                        </div>
                    </div>
                ) : (
                    rows.map((r) => (
                        <div
                            key={r.paperId}
                            data-testid={PREDICTION.tableRow(r.paperId)}
                            className="flex flex-col md:flex-row md:items-center px-4 py-3 border-b border-border/70 last:border-b-0 hover:bg-accent/40 transition-colors"
                        >
                            <div className="flex-1 min-w-0 md:pr-4">
                                <div className="flex items-center gap-2 mb-0.5">
                                    <span className="id-token">
                                        {r.paperId}
                                    </span>
                                </div>
                                <div className="text-sm text-foreground truncate">
                                    {r.title}
                                </div>
                            </div>
                            <div className="flex items-center gap-0 mt-2 md:mt-0">
                                <Cell className="w-16 shrink-0 text-right font-mono">
                                    {r.year}
                                </Cell>
                                <Cell className="w-24 shrink-0 overflow-hidden text-left">
                                    <span
                                        className="block truncate font-mono text-xs uppercase tracking-[0.12em] text-muted-foreground"
                                        title={r.venue || ""}
                                    >
                                        {r.venue}
                                    </span>
                                </Cell>
                                <Cell className="w-24 shrink-0 text-right font-mono">
                                    {r.predicted}
                                </Cell>
                                <Cell className="w-24 shrink-0 text-right font-mono">
                                    {r.actual}
                                </Cell>
                                <Cell
                                    className={`w-24 shrink-0 text-right font-mono ${
                                        Math.abs(r.error) >= 12
                                            ? "text-teal"
                                            : "text-foreground"
                                    }`}
                                >
                                    {r.error > 0 ? "+" : ""}
                                    {r.error}
                                </Cell>
                            </div>
                        </div>
                    ))
                )}
            </div>
        </div>
    );
};

const Cell = ({ children, className = "" }) => (
    <div className={`text-sm ${className}`}>{children}</div>
);
