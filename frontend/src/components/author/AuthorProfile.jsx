import React from "react";
import { AUTHOR } from "@/constants/testIds";
import { X, TrendingUp, ArrowUpRight } from "lucide-react";

const formatN = (n) => n.toLocaleString("en-US");

const KPI = ({ label, value, sub, testId, mono = true, trend }) => (
    <div className="bg-card p-5 flex flex-col justify-between min-h-[112px]">
        <div className="flex items-center justify-between">
            <span className="overline">{label}</span>
            {trend != null && (
                <span className="flex items-center gap-1 font-mono text-[10.5px] uppercase tracking-[0.18em] text-teal">
                    <TrendingUp className="w-3 h-3" strokeWidth={2} />
                    +{trend}%
                </span>
            )}
        </div>
        <div
            data-testid={testId}
            className={`${
                mono ? "font-mono" : "font-heading"
            } text-3xl md:text-4xl tracking-tighter text-foreground`}
        >
            {value}
        </div>
        {sub && (
            <div className="text-xs text-muted-foreground truncate mt-1">
                {sub}
            </div>
        )}
    </div>
);

/**
 * @param {{ author: any, onClear: () => void }} props
 */
export const AuthorProfile = ({ author, onClear }) => {
    if (!author) return null;
    return (
        <section
            data-testid={AUTHOR.profile}
            className="animate-fade-in space-y-5"
        >
            {/* Header row */}
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
                <div className="min-w-0">
                    <div className="flex items-center gap-2 mb-2">
                        <span className="overline">Author Node</span>
                        <span className="id-token">{author.id}</span>
                    </div>
                    <h1 className="font-heading text-3xl md:text-4xl font-semibold tracking-tight truncate">
                        {author.name}
                    </h1>
                    <div className="mt-2 flex items-center gap-2 text-muted-foreground text-sm">
                        <span className="truncate">{author.affiliation}</span>
                        <ArrowUpRight
                            className="w-3.5 h-3.5 shrink-0"
                            strokeWidth={1.75}
                        />
                    </div>
                    {(author.researchAreas || []).length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                            {author.researchAreas.map((area) => (
                                <span
                                    key={area}
                                    className="font-mono text-[10.5px] uppercase tracking-[0.16em] px-2 py-1 border border-border text-muted-foreground"
                                >
                                    {area}
                                </span>
                            ))}
                        </div>
                    )}
                </div>

                <button
                    data-testid={AUTHOR.clearSelection}
                    onClick={onClear}
                    className="shrink-0 h-9 px-3 border border-border rounded-md text-xs font-mono uppercase tracking-[0.18em] text-muted-foreground hover:text-foreground hover:border-teal transition-colors flex items-center gap-1.5 self-start"
                >
                    <X className="w-3.5 h-3.5" strokeWidth={2} />
                    Clear selection
                </button>
            </div>

            {/* KPI grid */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-border border border-border rounded-md overflow-hidden">
                <KPI
                    label="Total Papers"
                    value={formatN(author.totalPapers)}
                    sub="Authored (all-time)"
                    testId={AUTHOR.kpiPapers}
                />
                <KPI
                    label="Citations"
                    value={formatN(author.totalCitations)}
                    sub="Incoming edges"
                    trend={Math.round((author.totalCitations % 900) / 100) + 3}
                    testId={AUTHOR.kpiCitations}
                />
                <KPI
                    label="h-index"
                    value={author.hIndex}
                    sub="Papers · citation count"
                    testId={AUTHOR.kpiHIndex}
                />
                <KPI
                    label="Co-authors"
                    value={(author.coAuthorIds || []).length}
                    sub="Distinct edges (level 1)"
                    testId={AUTHOR.kpiAffiliation}
                />
            </div>
        </section>
    );
};
