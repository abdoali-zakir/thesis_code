import React, { useMemo, useState } from "react";
import { PREDICTION } from "@/constants/testIds";

/**
 * Custom SVG scatter plot with a diagonal reference line and outlier highlighting.
 *
 * @param {{
 *   points: Array<{paperId:string,predicted:number,actual:number,title:string,year:number,venue:string}>,
 *   modelLabel: string,
 *   modelKey: string,
 * }} props
 */
export const ScatterPlot = ({ points, modelLabel, modelKey }) => {
    const [hovered, setHovered] = useState(null);

    const layout = useMemo(() => {
        const width = 720;
        const height = 460;
        const padding = { top: 24, right: 40, bottom: 44, left: 56 };

        // Consistent max across models for comparable axes
        const rawMax = points.reduce(
            (m, p) => Math.max(m, p.predicted, p.actual),
            0,
        );
        // Round up to nearest 20 for clean ticks
        const axisMax = Math.max(60, Math.ceil(rawMax / 20) * 20);

        const innerW = width - padding.left - padding.right;
        const innerH = height - padding.top - padding.bottom;

        const xScale = (v) => padding.left + (v / axisMax) * innerW;
        const yScale = (v) =>
            padding.top + innerH - (v / axisMax) * innerH;

        const tickCount = 6;
        const ticks = Array.from({ length: tickCount + 1 }, (_, i) =>
            Math.round((i / tickCount) * axisMax),
        );

        // Prefer backend is_outlier (top 10% abs error); else local heuristic
        const errors = points.map((p) => Math.abs(p.predicted - p.actual));
        const mae =
            errors.reduce((s, e) => s + e, 0) / Math.max(1, points.length);
        const outlierThreshold = Math.max(8, mae * 2.4);

        const plotted = points.map((p) => ({
            ...p,
            x: xScale(p.actual),
            y: yScale(p.predicted),
            error: p.predicted - p.actual,
            isOutlier:
                typeof p.isOutlier === "boolean"
                    ? p.isOutlier
                    : Math.abs(p.predicted - p.actual) >= outlierThreshold,
        }));

        return {
            width,
            height,
            padding,
            innerW,
            innerH,
            xScale,
            yScale,
            axisMax,
            ticks,
            plotted,
            outlierThreshold,
        };
    }, [points]);

    return (
        <div
            data-testid={PREDICTION.scatterPlot}
            className="surface rounded-md p-4 md:p-5"
        >
            <div className="flex items-start justify-between mb-3">
                <div>
                    <div className="overline">Prediction vs actual</div>
                    <div className="mt-1 font-heading text-lg font-medium">
                        {modelLabel}
                    </div>
                </div>
                <div className="hidden md:flex items-center gap-4 text-[10.5px] font-mono uppercase tracking-[0.18em] text-muted-foreground">
                    <LegendMark shape="dot" label="prediction" />
                    <LegendMark shape="ring" label="outlier" />
                    <LegendMark shape="line" label="y = x" />
                </div>
            </div>

            <div className="relative">
                <svg
                    viewBox={`0 0 ${layout.width} ${layout.height}`}
                    className="w-full h-[420px] md:h-[460px]"
                    role="img"
                    aria-label={`Scatter plot: ${modelLabel}`}
                >
                    {/* Plot background */}
                    <rect
                        x={layout.padding.left}
                        y={layout.padding.top}
                        width={layout.innerW}
                        height={layout.innerH}
                        fill="transparent"
                        stroke="hsl(var(--border))"
                        strokeWidth="1"
                    />

                    {/* Gridlines */}
                    {layout.ticks.map((t, i) => {
                        if (i === 0) return null;
                        return (
                            <g key={`grid-${t}`}>
                                <line
                                    x1={layout.xScale(t)}
                                    y1={layout.padding.top}
                                    x2={layout.xScale(t)}
                                    y2={
                                        layout.padding.top + layout.innerH
                                    }
                                    stroke="hsl(var(--border))"
                                    strokeWidth="0.5"
                                    opacity="0.5"
                                    strokeDasharray="2 3"
                                />
                                <line
                                    x1={layout.padding.left}
                                    y1={layout.yScale(t)}
                                    x2={
                                        layout.padding.left + layout.innerW
                                    }
                                    y2={layout.yScale(t)}
                                    stroke="hsl(var(--border))"
                                    strokeWidth="0.5"
                                    opacity="0.5"
                                    strokeDasharray="2 3"
                                />
                            </g>
                        );
                    })}

                    {/* Reference y = x line */}
                    <line
                        x1={layout.xScale(0)}
                        y1={layout.yScale(0)}
                        x2={layout.xScale(layout.axisMax)}
                        y2={layout.yScale(layout.axisMax)}
                        stroke="hsl(var(--foreground))"
                        strokeWidth="1.25"
                        strokeDasharray="5 5"
                        opacity="0.55"
                    />
                    <text
                        x={layout.xScale(layout.axisMax) - 8}
                        y={layout.yScale(layout.axisMax) + 14}
                        textAnchor="end"
                        fill="hsl(var(--muted-foreground))"
                        fontSize="10.5"
                        fontFamily="JetBrains Mono, monospace"
                    >
                        y = x
                    </text>

                    {/* Axis ticks + labels */}
                    {layout.ticks.map((t) => (
                        <g key={`t-${t}`}>
                            <text
                                x={layout.xScale(t)}
                                y={
                                    layout.padding.top +
                                    layout.innerH +
                                    16
                                }
                                textAnchor="middle"
                                fill="hsl(var(--muted-foreground))"
                                fontSize="10.5"
                                fontFamily="JetBrains Mono, monospace"
                            >
                                {t}
                            </text>
                            <text
                                x={layout.padding.left - 10}
                                y={layout.yScale(t) + 3}
                                textAnchor="end"
                                fill="hsl(var(--muted-foreground))"
                                fontSize="10.5"
                                fontFamily="JetBrains Mono, monospace"
                            >
                                {t}
                            </text>
                        </g>
                    ))}

                    {/* Axis titles */}
                    <text
                        x={layout.padding.left + layout.innerW / 2}
                        y={layout.height - 8}
                        textAnchor="middle"
                        fill="hsl(var(--muted-foreground))"
                        fontSize="10.5"
                        fontFamily="JetBrains Mono, monospace"
                        letterSpacing="0.18em"
                    >
                        ACTUAL CITATION GROWTH · 2025
                    </text>
                    <text
                        transform={`translate(${
                            layout.padding.left - 42
                        }, ${
                            layout.padding.top + layout.innerH / 2
                        }) rotate(-90)`}
                        textAnchor="middle"
                        fill="hsl(var(--muted-foreground))"
                        fontSize="10.5"
                        fontFamily="JetBrains Mono, monospace"
                        letterSpacing="0.18em"
                    >
                        PREDICTED CITATION GROWTH
                    </text>

                    {/* Points */}
                    <g key={modelKey}>
                        {layout.plotted.map((p) => (
                            <circle
                                key={p.paperId}
                                data-testid={PREDICTION.scatterPoint(
                                    p.paperId,
                                )}
                                cx={p.x}
                                cy={p.y}
                                r={p.isOutlier ? 4.2 : 3}
                                fill={
                                    p.isOutlier
                                        ? "hsl(var(--teal))"
                                        : "hsl(var(--foreground))"
                                }
                                fillOpacity={p.isOutlier ? 0.9 : 0.35}
                                stroke={
                                    p.isOutlier
                                        ? "hsl(var(--teal))"
                                        : "transparent"
                                }
                                strokeWidth={p.isOutlier ? 1.2 : 0}
                                onMouseEnter={() => setHovered(p)}
                                onMouseLeave={() => setHovered(null)}
                                style={{ cursor: "pointer" }}
                            />
                        ))}
                    </g>

                    {/* Hover tooltip */}
                    {hovered && (
                        <g pointerEvents="none">
                            <line
                                x1={layout.padding.left}
                                y1={hovered.y}
                                x2={hovered.x}
                                y2={hovered.y}
                                stroke="hsl(var(--teal))"
                                strokeWidth="0.75"
                                strokeDasharray="2 3"
                                opacity="0.7"
                            />
                            <line
                                x1={hovered.x}
                                y1={hovered.y}
                                x2={hovered.x}
                                y2={
                                    layout.padding.top + layout.innerH
                                }
                                stroke="hsl(var(--teal))"
                                strokeWidth="0.75"
                                strokeDasharray="2 3"
                                opacity="0.7"
                            />
                            <rect
                                x={
                                    hovered.x + 10 >
                                    layout.padding.left +
                                        layout.innerW - 220
                                        ? hovered.x - 230
                                        : hovered.x + 10
                                }
                                y={Math.max(hovered.y - 68, layout.padding.top)}
                                width="220"
                                height="62"
                                fill="hsl(var(--popover))"
                                stroke="hsl(var(--border))"
                                strokeWidth="1"
                            />
                            <text
                                x={
                                    hovered.x + 10 >
                                    layout.padding.left +
                                        layout.innerW - 220
                                        ? hovered.x - 222
                                        : hovered.x + 18
                                }
                                y={
                                    Math.max(
                                        hovered.y - 68,
                                        layout.padding.top,
                                    ) + 18
                                }
                                fill="hsl(var(--foreground))"
                                fontSize="11"
                                fontFamily="Manrope, sans-serif"
                                fontWeight="500"
                            >
                                {truncate(hovered.title, 32)}
                            </text>
                            <text
                                x={
                                    hovered.x + 10 >
                                    layout.padding.left +
                                        layout.innerW - 220
                                        ? hovered.x - 222
                                        : hovered.x + 18
                                }
                                y={
                                    Math.max(
                                        hovered.y - 68,
                                        layout.padding.top,
                                    ) + 34
                                }
                                fill="hsl(var(--muted-foreground))"
                                fontSize="10"
                                fontFamily="JetBrains Mono, monospace"
                            >
                                {`${hovered.venue} · ${hovered.year}`}
                            </text>
                            <text
                                x={
                                    hovered.x + 10 >
                                    layout.padding.left +
                                        layout.innerW - 220
                                        ? hovered.x - 222
                                        : hovered.x + 18
                                }
                                y={
                                    Math.max(
                                        hovered.y - 68,
                                        layout.padding.top,
                                    ) + 52
                                }
                                fill="hsl(var(--foreground))"
                                fontSize="10.5"
                                fontFamily="JetBrains Mono, monospace"
                            >
                                {`pred ${hovered.predicted}  ·  act ${hovered.actual}  ·  err ${
                                    hovered.error > 0 ? "+" : ""
                                }${hovered.error}`}
                            </text>
                        </g>
                    )}
                </svg>
            </div>

            <div className="mt-3 flex items-center justify-between border-t border-border pt-3">
                <span className="font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted-foreground">
                    n = {layout.plotted.length}
                </span>
                <span className="font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted-foreground">
                    outlier threshold |err| ≥ {layout.outlierThreshold.toFixed(1)}
                </span>
            </div>
        </div>
    );
};

const LegendMark = ({ shape, label }) => (
    <span className="flex items-center gap-1.5">
        {shape === "dot" && (
            <span
                className="w-2 h-2 rounded-full"
                style={{ background: "hsl(var(--foreground) / 0.5)" }}
            />
        )}
        {shape === "ring" && (
            <span
                className="w-2.5 h-2.5 rounded-full"
                style={{
                    background: "hsl(var(--teal))",
                    outline: "1px solid hsl(var(--teal))",
                }}
            />
        )}
        {shape === "line" && (
            <span
                className="w-4 h-px block"
                style={{
                    background:
                        "repeating-linear-gradient(90deg, hsl(var(--foreground)) 0 3px, transparent 3px 6px)",
                    opacity: 0.6,
                }}
            />
        )}
        {label}
    </span>
);

const truncate = (s, n) =>
    s && s.length > n ? s.slice(0, n - 1) + "…" : s;
