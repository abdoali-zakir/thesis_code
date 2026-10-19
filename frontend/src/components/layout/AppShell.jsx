import React, { useEffect, useState } from "react";
import { Outlet } from "react-router-dom";
import { Sidebar, MobileNav } from "./Sidebar";
import { Topbar } from "./Topbar";

const STORAGE_KEY = "citation-graph-theme";

export const AppShell = () => {
    const [theme, setTheme] = useState(() => {
        if (typeof window === "undefined") return "dark";
        const stored = window.localStorage.getItem(STORAGE_KEY);
        return stored === "light" ? "light" : "dark";
    });

    useEffect(() => {
        const root = document.documentElement;
        if (theme === "dark") root.classList.add("dark");
        else root.classList.remove("dark");
        window.localStorage.setItem(STORAGE_KEY, theme);
    }, [theme]);

    const toggle = () =>
        setTheme((t) => (t === "dark" ? "light" : "dark"));

    return (
        <div className="min-h-screen flex flex-col md:flex-row">
            <Sidebar />
            <div className="flex-1 flex flex-col min-w-0">
                <Topbar theme={theme} onToggleTheme={toggle} />
                <MobileNav />
                <main className="flex-1 overflow-x-hidden">
                    <Outlet />
                </main>
            </div>
        </div>
    );
};
