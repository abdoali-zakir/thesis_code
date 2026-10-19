import React, { useMemo, useState } from "react";
import { AUTHOR } from "@/constants/testIds";

/**
 * Stylized force-directed-ish SVG network graph.
 * Central node = selected author.
 * Inner ring   = co-authors (from neighborhood API).
 * Outer arc    = a sample of their papers.
 *
 * Positions are deterministic (angle-based) so the layout is stable.
 *
 * @param {{ author: any, neighborhood?: { nodes: any[], edges: any[] } }} props
 */
export const NetworkGraph = ({ author, neighborhood }) => {
    const [hovered, setHovered] = useState(null);

    const layout = useMemo(() => {
        if (!author) return null;
        const cx = 320;
        const cy = 220;
        const innerR = 118;
        const outerR = 190;

        const nodes = neighborhood?.nodes || [];
        const coAuthors = nodes
            .filter((n) => n.type === "author" && n.id !== author.id)
            .slice(0, 5);
        const papers = nodes
            .filter((n) => n.type === "paper")
            .slice(0, 6);

        const coAuthorNodes = coAuthors.map((a, i) => {
            const angle =
                -Math.PI / 2 +
                (i * (2 * Math.PI)) / Math.max(1, coAuthors.length);
            return {
                id: a.id,
                type: "author",
                label: a.label || a.name || a.id,
                sub: "co-author",
                x: cx + innerR * Math.cos(angle),
                y: cy + innerR * Math.sin(angle),
                r: 8,
            };
        });

        const paperNodes = papers.map((p, i) => {
            const angle =
                -Math.PI / 2 +
                Math.PI / (papers.length + 1) +
                (i * (2 * Math.PI)) / Math.max(1, papers.length + 0.5);
            return {
                id: p.id,
                type: "paper",
                label: p.label || p.title || p.id,
                sub: "paper",
                x: cx + outerR * Math.cos(angle),
                y: cy + outerR * Math.sin(angle),
                r: 5.5,
            };
        });

        const center = {
            id: author.id,
            type: "center",
            label: author.name,
            sub: author.affiliation,
            x: cx,
            y: cy,
            r: 14,
        };

        const edges = [
            ...coAuthorNodes.map((n) => ({
                a: center,
                b: n,
                kind: "coauthor",
            })),
            ...paperNodes.map((n) => ({ a: center, b: n, kind: "authored" })),
            ...(coAuthorNodes.length >= 3
                ? [
                      { a: coAuthorNodes[0], b: coAuthorNodes[2], kind: "weak" },
                      {
                          a: coAuthorNodes[1],
                          b: coAuthorNodes[3 % coAuthorNodes.length],
                          kind: "weak",
                      },
                  ]
                : []),
        ];

        return {
            cx,
            cy,
            center,
            nodes: [center, ...coAuthorNodes, ...paperNodes],
            edges,
        };
    }, [author, neighborhood]);

    if (!layout) return null;

    return (
        <div
            data-testid={AUTHOR.networkGraph}
            className="surface rounded-md p-4 md:p-5 overflow-hidden"
        >
            <div className="flex items-start justify-between mb-3">
                <div>
                    <div className="overline">Neighborhood graph</div>
                    <div className="mt-1 font-heading text-lg font-medium">
                        Level-1 ego network
                    </div>
                </div>
                <div className="flex items-center gap-3 text-[10.5px] font-mono uppercase tracking-[0.18em] text-muted-foreground">
                    <LegendDot color="teal" label="selected" />
                    <LegendDot color="muted" label="co-author" />
                    <LegendDot color="paper" label="paper" />
                </div>
            </div>

            <div className="relative">
                <svg
                    viewBox="0 0 640 440"
                    className="w-full h-[380px] md:h-[420px]"
                    role="img"
                    aria-label="Ego network graph"
                >
                    <defs>
                        <pattern
                            id="graph-grid"
                            width="24"
                            height="24"
                            patternUnits="userSpaceOnUse"
                        >
                            <path
                                d="M 24 0 L 0 0 0 24"
                                fill="none"
                                stroke="hsl(var(--grid-line-strong))"
                                strokeWidth="0.7"
                            />
                        </pattern>
                        <radialGradient id="center-glow" cx="50%" cy="50%" r="50%">
                            <stop
                                offset="0%"
                                stopColor="hsl(var(--teal))"
                                stopOpacity="0.35"
                            />
                            <stop
                                offset="100%"
                                stopColor="hsl(var(--teal))"
                                stopOpacity="0"
                            />
                        </radialGradient>
                    </defs>

                    <rect
                        x="0"
                        y="0"
                        width="640"
                        height="440"
                        fill="url(#graph-grid)"
                    />

                    <circle
                        cx={layout.cx}
                        cy={layout.cy}
                        r={118}
                        fill="none"
                        stroke="hsl(var(--border))"
                        strokeDasharray="3 5"
                        strokeWidth="1"
                        opacity="0.65"
                    />
                    <circle
                        cx={layout.cx}
                        cy={layout.cy}
                        r={190}
                        fill="none"
                        stroke="hsl(var(--border))"
                        strokeDasharray="3 5"
                        strokeWidth="1"
                        opacity="0.4"
                    />

                    {layout.edges.map((e, i) => (
                        <line
                            key={i}
                            x1={e.a.x}
                            y1={e.a.y}
                            x2={e.b.x}
                            y2={e.b.y}
                            stroke={
                                e.kind === "authored"
                                    ? "hsl(var(--teal) / 0.55)"
                                    : e.kind === "coauthor"
                                      ? "hsl(var(--muted-foreground) / 0.55)"
                                      : "hsl(var(--border))"
                            }
                            strokeWidth={e.kind === "weak" ? 0.75 : 1}
                        />
                    ))}

                    <circle
                        cx={layout.center.x}
                        cy={layout.center.y}
                        r="34"
                        fill="url(#center-glow)"
                    />

                    {layout.nodes.map((n) => {
                        const isCenter = n.type === "center";
                        const isPaper = n.type === "paper";
                        const isHovered = hovered?.id === n.id;
                        const fill = isCenter
                            ? "hsl(var(--teal))"
                            : isPaper
                              ? "hsl(var(--card))"
                              : "hsl(var(--muted-foreground) / 0.85)";
                        const stroke = isCenter
                            ? "hsl(var(--teal))"
                            : isPaper
                              ? "hsl(var(--teal) / 0.75)"
                              : "hsl(var(--foreground) / 0.15)";
                        return (
                            <g
                                key={n.id}
                                onMouseEnter={() => setHovered(n)}
                                onMouseLeave={() => setHovered(null)}
                                style={{ cursor: "pointer" }}
                            >
                                {isCenter && (
                                    <circle
                                        cx={n.x}
                                        cy={n.y}
                                        r={n.r}
                                        fill="none"
                                        stroke="hsl(var(--teal))"
                                        strokeWidth="1.2"
                                        className="node-pulse"
                                    />
                                )}
                                {isPaper ? (
                                    <rect
                                        x={n.x - n.r}
                                        y={n.y - n.r}
                                        width={n.r * 2}
                                        height={n.r * 2}
                                        fill={fill}
                                        stroke={stroke}
                                        strokeWidth="1.2"
                                        transform={`rotate(45 ${n.x} ${n.y})`}
                                    />
                                ) : (
                                    <circle
                                        cx={n.x}
                                        cy={n.y}
                                        r={n.r}
                                        fill={fill}
                                        stroke={stroke}
                                        strokeWidth={isCenter ? 1.5 : 1}
                                    />
                                )}
                                {isCenter && (
                                    <text
                                        x={n.x}
                                        y={n.y + n.r + 20}
                                        textAnchor="middle"
                                        fill="hsl(var(--foreground))"
                                        fontSize="11"
                                        fontFamily="JetBrains Mono, monospace"
                                        letterSpacing="0.06em"
                                    >
                                        {(n.label || "").toUpperCase()}
                                    </text>
                                )}
                                {!isCenter && (
                                    <text
                                        x={n.x + (isPaper ? 10 : 12)}
                                        y={n.y + 3}
                                        fill={
                                            isHovered
                                                ? "hsl(var(--foreground))"
                                                : "hsl(var(--muted-foreground))"
                                        }
                                        fontSize="10.5"
                                        fontFamily="JetBrains Mono, monospace"
                                    >
                                        {isPaper
                                            ? truncate(n.label, 24)
                                            : truncate(n.label, 16)}
                                    </text>
                                )}
                                {isHovered && !isCenter && (
                                    <NodeTooltip node={n} />
                                )}
                            </g>
                        );
                    })}
                </svg>
            </div>

            <div className="mt-3 flex items-center justify-between border-t border-border pt-3">
                <span className="font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted-foreground">
                    depth = 1 · sample of 5 co-authors + 6 papers
                </span>
                <span className="font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted-foreground">
                    layout: static · pos_seed={author.id.slice(-6)}
                </span>
            </div>
        </div>
    );
};

const NodeTooltip = ({ node }) => (
    <g pointerEvents="none">
        <rect
            x={node.x + 14}
            y={node.y - 34}
            width={Math.min(220, (node.label || "").length * 6.5 + 40)}
            height="42"
            rx="3"
            fill="hsl(var(--popover))"
            stroke="hsl(var(--border))"
            strokeWidth="1"
        />
        <text
            x={node.x + 22}
            y={node.y - 18}
            fill="hsl(var(--foreground))"
            fontSize="11"
            fontFamily="Manrope, sans-serif"
            fontWeight="500"
        >
            {truncate(node.label, 28)}
        </text>
        <text
            x={node.x + 22}
            y={node.y - 5}
            fill="hsl(var(--muted-foreground))"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
        >
            {truncate(node.sub, 32)}
        </text>
    </g>
);

const LegendDot = ({ color, label }) => {
    let bg = "hsl(var(--muted-foreground))";
    let shape = "circle";
    if (color === "teal") bg = "hsl(var(--teal))";
    if (color === "paper") {
        bg = "hsl(var(--card))";
        shape = "square";
    }
    return (
        <span className="flex items-center gap-1.5">
            {shape === "circle" ? (
                <span
                    className="w-2 h-2 rounded-full"
                    style={{
                        background: bg,
                        outline:
                            color === "paper"
                                ? "1px solid hsl(var(--teal))"
                                : "none",
                    }}
                />
            ) : (
                <span
                    className="w-2 h-2 rotate-45"
                    style={{
                        background: bg,
                        outline: "1px solid hsl(var(--teal))",
                    }}
                />
            )}
            {label}
        </span>
    );
};

const truncate = (s, n) =>
    s && s.length > n ? s.slice(0, n - 1) + "…" : s;
