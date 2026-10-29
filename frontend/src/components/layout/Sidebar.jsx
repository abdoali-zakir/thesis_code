import React from "react";
import { NavLink } from "react-router-dom";
import { Network, LineChart, GitBranch, Database, Table2 } from "lucide-react";
import { LAYOUT } from "@/constants/testIds";

const NAV_ITEMS = [
    {
        to: "/authors",
        label: "Author Explorer",
        icon: Network,
        testId: LAYOUT.sidebarNavAuthors,
        hint: "Search + neighborhood",
    },
    {
        to: "/predictions",
        label: "Citation Growth",
        icon: LineChart,
        testId: LAYOUT.sidebarNavPredictions,
        hint: "Model evaluation",
    },
    {
        to: "/ablation",
        label: "Ablation",
        icon: Table2,
        testId: LAYOUT.sidebarNavAblation,
        hint: "Stage record",
    },
];

export const Sidebar = () => {
    return (
        <aside
            data-testid={LAYOUT.sidebar}
            className="hidden md:flex md:w-64 shrink-0 flex-col border-r border-border bg-card"
        >
            {/* Brand */}
            <div className="h-16 px-5 flex items-center border-b border-border">
                <div className="flex items-center gap-2.5">
                    <div className="relative">
                        <div className="w-7 h-7 border border-teal grid place-items-center">
                            <GitBranch className="w-3.5 h-3.5 text-teal" strokeWidth={2} />
                        </div>
                    </div>
                    <div className="flex flex-col leading-tight">
                        <span className="font-heading text-[15px] font-semibold tracking-tight">
                            Citation Graph
                        </span>
                        <span className="overline">DBLP · v0.1</span>
                    </div>
                </div>
            </div>

            {/* Nav */}
            <nav className="flex-1 py-4">
                <div className="px-5 mb-3 overline">Views</div>
                <ul className="space-y-0.5">
                    {NAV_ITEMS.map(({ to, label, icon: Icon, testId, hint }) => (
                        <li key={to}>
                            <NavLink
                                data-testid={testId}
                                to={to}
                                className={({ isActive }) =>
                                    [
                                        "group flex items-center gap-3 px-5 py-2.5 border-l-2 transition-colors",
                                        isActive
                                            ? "border-l-teal text-foreground"
                                            : "border-l-transparent text-muted-foreground hover:text-foreground hover:border-l-border",
                                    ].join(" ")
                                }
                            >
                                {({ isActive }) => (
                                    <>
                                        <Icon
                                            className={`w-4 h-4 ${
                                                isActive
                                                    ? "text-teal"
                                                    : "text-muted-foreground group-hover:text-foreground"
                                            }`}
                                            strokeWidth={1.75}
                                        />
                                        <div className="flex flex-col">
                                            <span className="text-sm font-medium leading-tight">
                                                {label}
                                            </span>
                                            <span className="text-[10.5px] font-mono uppercase tracking-[0.18em] text-muted-foreground/80">
                                                {hint}
                                            </span>
                                        </div>
                                    </>
                                )}
                            </NavLink>
                        </li>
                    ))}
                </ul>
            </nav>

            {/* Footer status */}
            <div className="border-t border-border p-4 space-y-3">
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Database className="w-3.5 h-3.5" strokeWidth={1.75} />
                    <span className="font-mono">
                        DBLP-2025-Q1
                    </span>
                </div>
                <div className="flex items-center gap-2">
                    <span className="relative flex w-2 h-2">
                        <span className="absolute inline-flex h-full w-full rounded-full bg-teal/40 animate-ping" />
                        <span className="relative inline-flex w-2 h-2 rounded-full bg-teal" />
                    </span>
                    <span className="font-mono text-[10.5px] uppercase tracking-[0.2em] text-muted-foreground">
                        graph online
                    </span>
                </div>
            </div>
        </aside>
    );
};

// Mobile / tablet horizontal navigation strip
export const MobileNav = () => {
    return (
        <nav className="md:hidden flex border-b border-border bg-card">
            {NAV_ITEMS.map(({ to, label, icon: Icon, testId }) => (
                <NavLink
                    key={to}
                    data-testid={`${testId}-mobile`}
                    to={to}
                    className={({ isActive }) =>
                        [
                            "flex-1 flex items-center justify-center gap-2 py-3 text-xs font-medium border-b-2 transition-colors",
                            isActive
                                ? "border-b-teal text-foreground"
                                : "border-b-transparent text-muted-foreground",
                        ].join(" ")
                    }
                >
                    <Icon className="w-3.5 h-3.5" strokeWidth={1.75} />
                    {label}
                </NavLink>
            ))}
        </nav>
    );
};
