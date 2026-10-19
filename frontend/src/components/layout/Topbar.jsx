import React from "react";
import { Sun, Moon, Clock } from "lucide-react";
import { LAYOUT } from "@/constants/testIds";
import { api } from "@/lib/api";
import { adaptStats } from "@/lib/adapters";
import { useApi } from "@/hooks/useApi";

const formatN = (n) =>
    typeof n === "number" ? n.toLocaleString("en-US") : "—";

export const Topbar = ({ theme, onToggleTheme }) => {
    const { data, loading, error } = useApi(
        (signal) => api.stats({ signal }).then(adaptStats),
        [],
    );

    const papers = data?.papers;
    const authors = data?.authors;
    const citations = data?.citations;
    const [yStart, yEnd] = data?.yearRange || ["—", "—"];
    const ingested = data?.lastIngestedAt
        ? new Date(data.lastIngestedAt).toISOString().slice(0, 10)
        : "—";

    return (
        <header
            data-testid={LAYOUT.topbar}
            className="h-16 border-b border-border bg-background/80 backdrop-blur-xl sticky top-0 z-30"
        >
            <div className="h-full px-4 md:px-6 flex items-center justify-between gap-4">
                {/* Dataset stats */}
                <div
                    data-testid={LAYOUT.topbarStats}
                    className="flex items-center gap-4 md:gap-6 min-w-0 overflow-x-auto no-scrollbar"
                >
                    {error ? (
                        <span className="text-xs text-muted-foreground font-mono uppercase tracking-[0.14em]">
                            Backend unavailable
                        </span>
                    ) : (
                        <>
                            <StatBlock
                                label="Papers"
                                value={loading ? "…" : formatN(papers)}
                            />
                            <Divider />
                            <StatBlock
                                label="Authors"
                                value={loading ? "…" : formatN(authors)}
                            />
                            <Divider />
                            <StatBlock
                                label="Citations"
                                value={loading ? "…" : formatN(citations)}
                                hideOnSmall
                            />
                            <Divider className="hidden md:block" />
                            <StatBlock
                                label="Range"
                                value={
                                    loading || yStart === "—"
                                        ? "…"
                                        : `${yStart}–${yEnd}`
                                }
                                hideOnSmall
                            />
                        </>
                    )}
                </div>

                {/* Right cluster */}
                <div className="flex items-center gap-3 shrink-0">
                    <div
                        data-testid={LAYOUT.topbarDemoBadge}
                        title={
                            error
                                ? "Cannot reach FastAPI backend"
                                : "Connected to FastAPI + Neo4j"
                        }
                        className="hidden sm:flex items-center gap-1.5 px-2 py-1 border font-mono text-[10.5px] uppercase tracking-[0.22em]"
                        style={
                            error
                                ? {
                                      color: "hsl(var(--warn))",
                                      borderColor: "hsl(var(--warn) / 0.55)",
                                      background: "hsl(var(--warn-bg))",
                                  }
                                : {
                                      color: "hsl(var(--teal))",
                                      borderColor: "hsl(var(--teal) / 0.55)",
                                      background: "hsl(var(--teal-muted))",
                                  }
                        }
                    >
                        <span
                            className={`w-1.5 h-1.5 ${
                                error ? "bg-warn" : "bg-teal"
                            }`}
                        />
                        {error ? "offline" : "live"}
                    </div>

                    <div className="hidden lg:flex items-center gap-1.5 text-muted-foreground">
                        <Clock className="w-3.5 h-3.5" strokeWidth={1.75} />
                        <span className="font-mono text-[10.5px] uppercase tracking-[0.18em]">
                            ingested {ingested}
                        </span>
                    </div>

                    <button
                        data-testid={LAYOUT.themeToggle}
                        onClick={onToggleTheme}
                        aria-label="Toggle theme"
                        className="w-9 h-9 border border-border rounded-md flex items-center justify-center text-muted-foreground hover:text-foreground hover:border-teal transition-colors"
                    >
                        {theme === "dark" ? (
                            <Sun className="w-4 h-4" strokeWidth={1.75} />
                        ) : (
                            <Moon className="w-4 h-4" strokeWidth={1.75} />
                        )}
                    </button>
                </div>
            </div>
        </header>
    );
};

const StatBlock = ({ label, value, hideOnSmall = false }) => (
    <div className={`flex flex-col ${hideOnSmall ? "hidden md:flex" : ""}`}>
        <span className="overline">{label}</span>
        <span className="font-mono text-sm md:text-[15px] font-medium text-foreground tracking-tight">
            {value}
        </span>
    </div>
);

const Divider = ({ className = "" }) => (
    <span className={`h-8 w-px bg-border ${className}`} />
);
