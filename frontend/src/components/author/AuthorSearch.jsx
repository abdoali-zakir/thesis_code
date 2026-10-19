import React, { useEffect, useMemo, useRef, useState } from "react";
import { Search, Loader2 } from "lucide-react";
import { AUTHOR } from "@/constants/testIds";
import { api } from "@/lib/api";
import { adaptAuthorSearchHit } from "@/lib/adapters";

/**
 * @param {{ onSelect: (author: any) => void, selectedAuthorId?: string | null }} props
 */
export const AuthorSearch = ({ onSelect, selectedAuthorId }) => {
    const [query, setQuery] = useState("");
    const [open, setOpen] = useState(false);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [suggestions, setSuggestions] = useState([]);
    const [activeIndex, setActiveIndex] = useState(-1);
    const containerRef = useRef(null);
    const inputRef = useRef(null);

    // Debounced API suggestion lookup (300ms)
    useEffect(() => {
        if (query.trim().length < 2) {
            setSuggestions([]);
            setLoading(false);
            setError(null);
            return;
        }
        setLoading(true);
        setError(null);
        let cancelled = false;
        const t = setTimeout(() => {
            api.searchAuthors(query.trim(), 10)
                .then((rows) => {
                    if (cancelled) return;
                    setSuggestions((rows || []).map(adaptAuthorSearchHit));
                    setLoading(false);
                })
                .catch((err) => {
                    if (cancelled || err?.name === "AbortError") return;
                    setSuggestions([]);
                    setError(
                        err?.message ||
                            "Backend unavailable — is the FastAPI server running?",
                    );
                    setLoading(false);
                });
        }, 300);
        return () => {
            cancelled = true;
            clearTimeout(t);
        };
    }, [query]);

    // Close on outside click
    useEffect(() => {
        const onClick = (e) => {
            if (!containerRef.current) return;
            if (!containerRef.current.contains(e.target)) setOpen(false);
        };
        window.addEventListener("mousedown", onClick);
        return () => window.removeEventListener("mousedown", onClick);
    }, []);

    const showDropdown = open && query.trim().length >= 2;

    const handleSelect = (author) => {
        onSelect(author);
        setQuery("");
        setSuggestions([]);
        setOpen(false);
        setActiveIndex(-1);
        inputRef.current?.blur();
    };

    const handleKey = (e) => {
        if (!showDropdown) return;
        if (e.key === "ArrowDown") {
            e.preventDefault();
            setActiveIndex((i) => Math.min(i + 1, suggestions.length - 1));
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setActiveIndex((i) => Math.max(i - 1, 0));
        } else if (e.key === "Enter") {
            if (activeIndex >= 0 && suggestions[activeIndex]) {
                e.preventDefault();
                handleSelect(suggestions[activeIndex]);
            }
        } else if (e.key === "Escape") {
            setOpen(false);
            setActiveIndex(-1);
        }
    };

    const hint = useMemo(() => {
        if (error) return error;
        if (query.trim().length === 0)
            return "Try a surname from the DBLP subset…";
        if (query.trim().length < 2) return "Keep typing…";
        if (!loading && suggestions.length === 0)
            return `No matches for "${query.trim()}"`;
        return null;
    }, [query, loading, suggestions.length, error]);

    return (
        <div ref={containerRef} className="relative w-full">
            <div className="relative">
                <Search
                    className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none"
                    strokeWidth={1.75}
                />
                <input
                    ref={inputRef}
                    data-testid={AUTHOR.searchInput}
                    type="text"
                    value={query}
                    onChange={(e) => {
                        setQuery(e.target.value);
                        setOpen(true);
                        setActiveIndex(-1);
                    }}
                    onFocus={() => setOpen(true)}
                    onKeyDown={handleKey}
                    placeholder="Search authors by name, org, or paper title…"
                    className="w-full h-12 pl-10 pr-24 bg-card border border-border rounded-md text-sm placeholder:text-muted-foreground focus:outline-none focus:border-teal transition-colors"
                    autoComplete="off"
                />
                <div className="absolute right-3 top-1/2 -translate-y-1/2 flex items-center gap-2">
                    {loading && (
                        <Loader2
                            className="w-3.5 h-3.5 text-muted-foreground animate-spin"
                            strokeWidth={2}
                        />
                    )}
                    <kbd className="kbd hidden sm:inline-flex">/</kbd>
                    <span className="font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted-foreground hidden sm:inline">
                        search
                    </span>
                </div>
            </div>

            {showDropdown && (
                <div
                    data-testid={AUTHOR.searchSuggestions}
                    className="absolute z-40 mt-1.5 left-0 right-0 bg-popover border border-border rounded-md shadow-lg overflow-hidden animate-fade-in"
                >
                    <div className="flex items-center justify-between px-3 py-2 border-b border-border">
                        <span className="overline">
                            {loading
                                ? "resolving…"
                                : error
                                  ? "error"
                                  : `${suggestions.length} match${
                                        suggestions.length === 1 ? "" : "es"
                                    }`}
                        </span>
                        <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
                            /api/authors/search
                        </span>
                    </div>

                    {suggestions.length > 0 ? (
                        <ul className="max-h-80 overflow-y-auto">
                            {suggestions.map((author, idx) => (
                                <li key={author.id}>
                                    <button
                                        data-testid={AUTHOR.suggestionItem(
                                            author.id,
                                        )}
                                        type="button"
                                        onMouseEnter={() =>
                                            setActiveIndex(idx)
                                        }
                                        onClick={() => handleSelect(author)}
                                        className={`w-full text-left px-3.5 py-2.5 flex items-start gap-3 border-l-2 transition-colors ${
                                            idx === activeIndex
                                                ? "bg-accent border-l-teal"
                                                : "border-l-transparent hover:bg-accent/60"
                                        } ${
                                            selectedAuthorId === author.id
                                                ? "opacity-80"
                                                : ""
                                        }`}
                                    >
                                        <div className="pt-0.5 shrink-0">
                                            <span className="inline-block w-1.5 h-1.5 rounded-full bg-teal/70" />
                                        </div>
                                        <div className="flex-1 min-w-0">
                                            <div className="flex items-center justify-between gap-2">
                                                <span className="font-medium text-sm truncate">
                                                    {author.name}
                                                </span>
                                                <span className="font-mono text-[11px] text-muted-foreground shrink-0">
                                                    {author.totalPapers} papers
                                                </span>
                                            </div>
                                            <div className="mt-0.5 text-xs text-muted-foreground truncate">
                                                {author.affiliation}
                                            </div>
                                        </div>
                                    </button>
                                </li>
                            ))}
                        </ul>
                    ) : hint ? (
                        <div className="px-4 py-6 text-center">
                            <div className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
                                {hint}
                            </div>
                        </div>
                    ) : null}
                </div>
            )}
        </div>
    );
};
