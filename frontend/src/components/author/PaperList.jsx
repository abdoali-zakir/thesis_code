import React from "react";
import { AUTHOR } from "@/constants/testIds";
import { ChevronRight, Quote } from "lucide-react";

const formatN = (n) => n.toLocaleString("en-US");

/**
 * @param {{
 *   papers: any[],
 *   variant?: 'authored' | 'cited-by' | 'references',
 *   emptyLabel?: string,
 * }} props
 */
export const PaperList = ({ papers, variant = "authored" }) => {
    if (!papers || papers.length === 0) {
        return (
            <div className="dashed-empty min-h-[180px]">
                <div className="overline">no papers in this bucket</div>
                <p className="mt-3 max-w-sm text-sm text-muted-foreground">
                    Data for this section will populate once the backend is
                    connected.
                </p>
            </div>
        );
    }

    return (
        <ul className="divide-y divide-border border border-border rounded-md bg-card overflow-hidden">
            {papers.map((paper) => (
                <li key={paper.id}>
                    <button
                        type="button"
                        data-testid={AUTHOR.paperRow(paper.id)}
                        className="w-full text-left px-4 py-3.5 flex items-start gap-4 hover:bg-accent/50 transition-colors group"
                    >
                        <div className="flex-1 min-w-0">
                            <div className="flex items-center gap-2 mb-1">
                                <span className="id-token">{paper.id}</span>
                                <span className="w-px h-3 bg-border" />
                                <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
                                    {paper.venue}
                                </span>
                            </div>
                            <h4 className="text-[15px] font-medium leading-snug text-foreground group-hover:text-teal-strong transition-colors">
                                {paper.title}
                            </h4>
                            {variant === "cited-by" &&
                                paper.citingWhichPaperTitle && (
                                    <div className="mt-2 flex items-start gap-1.5 text-xs text-muted-foreground">
                                        <Quote
                                            className="w-3 h-3 mt-0.5 shrink-0 text-teal"
                                            strokeWidth={2}
                                        />
                                        <span className="truncate">
                                            cites{" "}
                                            <span className="italic">
                                                {paper.citingWhichPaperTitle}
                                            </span>
                                        </span>
                                    </div>
                                )}
                        </div>

                        <div className="flex items-center gap-4 shrink-0">
                            <div className="text-right">
                                <div className="overline mb-0.5">year</div>
                                <div className="font-mono text-sm text-foreground">
                                    {paper.year}
                                </div>
                            </div>
                            <div className="w-px h-8 bg-border" />
                            <div className="text-right w-20">
                                <div className="overline mb-0.5">citations</div>
                                <div className="font-mono text-sm text-foreground">
                                    {formatN(paper.citationCount)}
                                </div>
                            </div>
                            <ChevronRight
                                className="w-4 h-4 text-muted-foreground group-hover:text-teal transition-colors"
                                strokeWidth={1.75}
                            />
                        </div>
                    </button>
                </li>
            ))}
        </ul>
    );
};
