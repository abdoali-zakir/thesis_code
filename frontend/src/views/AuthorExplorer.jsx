import React, { useMemo, useState } from "react";
import { AUTHOR } from "@/constants/testIds";
import { AuthorSearch } from "@/components/author/AuthorSearch";
import { AuthorProfile } from "@/components/author/AuthorProfile";
import { PaperList } from "@/components/author/PaperList";
import { NetworkGraph } from "@/components/author/NetworkGraph";
import { EmptyState } from "@/components/common/EmptyState";
import {
    SkeletonKPIGrid,
    SkeletonRow,
} from "@/components/common/LoadingSkeleton";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Search } from "lucide-react";
import { api } from "@/lib/api";
import { adaptAuthorDetail } from "@/lib/adapters";
import { useApi } from "@/hooks/useApi";

const TABS = [
    { key: "authored", label: "Authored Papers", testId: AUTHOR.tabAuthored },
    { key: "cited-by", label: "Cited By", testId: AUTHOR.tabCitedBy },
    { key: "references", label: "References", testId: AUTHOR.tabReferences },
];

export default function AuthorExplorer() {
    const [selectedAuthorId, setSelectedAuthorId] = useState(null);
    const [activeTab, setActiveTab] = useState("authored");

    const { data, loading, error } = useApi(
        async (signal) => {
            if (!selectedAuthorId) return null;
            const [detail, neighborhood] = await Promise.all([
                api.authorDetail(selectedAuthorId, { signal }),
                api.authorNeighborhood(selectedAuthorId, { signal }),
            ]);
            return adaptAuthorDetail(detail, neighborhood);
        },
        [selectedAuthorId],
    );

    const author = data?.author || null;
    const paperBundle = data?.paperBundle || null;
    const neighborhood = data?.neighborhood || null;

    const tabCounts = useMemo(() => {
        if (!paperBundle) return {};
        return {
            authored:
                paperBundle.totals?.authored ?? paperBundle.authored.length,
            "cited-by":
                paperBundle.totals?.["cited-by"] ?? paperBundle.citedBy.length,
            references:
                paperBundle.totals?.references ??
                paperBundle.references.length,
        };
    }, [paperBundle]);

    return (
        <div
            data-testid={AUTHOR.view}
            className="max-w-[1400px] mx-auto px-4 md:px-8 py-6 md:py-8 space-y-6 md:space-y-8"
        >
            {/* Page header */}
            <div>
                <div className="overline mb-2">View · 01</div>
                <h1 className="font-heading text-2xl md:text-3xl font-semibold tracking-tight">
                    Author Explorer
                </h1>
                <p className="mt-1 text-sm text-muted-foreground max-w-2xl">
                    Traverse the DBLP co-authorship + citation graph starting
                    from any author node. Level-1 neighborhood, authored papers,
                    inbound &amp; outbound citation edges.
                </p>
            </div>

            {/* Search */}
            <div className="max-w-3xl">
                <AuthorSearch
                    onSelect={(a) => {
                        setSelectedAuthorId(a.id);
                        setActiveTab("authored");
                    }}
                    selectedAuthorId={selectedAuthorId}
                />
            </div>

            {/* Empty state or profile */}
            {!selectedAuthorId ? (
                <EmptyState
                    testId={AUTHOR.emptyState}
                    title="no author selected"
                    description="Start by searching for an author from the loaded DBLP subset. Suggestions come from Neo4j via /api/authors/search."
                    icon={<Search className="w-6 h-6" strokeWidth={1.5} />}
                />
            ) : error ? (
                <EmptyState
                    testId={AUTHOR.emptyState}
                    title="backend unavailable"
                    description={error}
                />
            ) : (
                <div className="space-y-6 md:space-y-8">
                    {/* Profile */}
                    {loading || !author ? (
                        <>
                            <div className="space-y-3">
                                <div className="skeleton h-3 w-24" />
                                <div className="skeleton h-9 w-72" />
                                <div className="skeleton h-3 w-52" />
                            </div>
                            <SkeletonKPIGrid />
                        </>
                    ) : (
                        <AuthorProfile
                            author={author}
                            onClear={() => setSelectedAuthorId(null)}
                        />
                    )}

                    {/* Content grid: papers (left) + graph (right) */}
                    <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
                        {/* Papers */}
                        <div className="xl:col-span-2">
                            <Tabs
                                value={activeTab}
                                onValueChange={setActiveTab}
                            >
                                <TabsList
                                    data-testid={AUTHOR.tabsList}
                                    className="w-full justify-start bg-transparent border-b border-border rounded-none h-auto p-0"
                                >
                                    {TABS.map((t) => (
                                        <TabsTrigger
                                            key={t.key}
                                            value={t.key}
                                            data-testid={t.testId}
                                            className="ide-tab data-[state=active]:bg-transparent data-[state=active]:shadow-none rounded-none"
                                        >
                                            <span>{t.label}</span>
                                            {!loading && paperBundle && (
                                                <span className="ml-2 font-mono text-[10.5px] text-muted-foreground">
                                                    {tabCounts[t.key] ?? 0}
                                                </span>
                                            )}
                                        </TabsTrigger>
                                    ))}
                                </TabsList>

                                {TABS.map((t) => (
                                    <TabsContent
                                        key={t.key}
                                        value={t.key}
                                        className="mt-4"
                                    >
                                        {loading || !paperBundle ? (
                                            <div className="border border-border rounded-md bg-card">
                                                {[...Array(4)].map((_, i) => (
                                                    <SkeletonRow key={i} />
                                                ))}
                                            </div>
                                        ) : (
                                            <div className="max-h-[560px] overflow-y-auto pr-1">
                                                <PaperList
                                                    papers={
                                                        t.key === "authored"
                                                            ? paperBundle.authored
                                                            : t.key ===
                                                                "cited-by"
                                                              ? paperBundle.citedBy
                                                              : paperBundle.references
                                                    }
                                                    variant={t.key}
                                                />
                                            </div>
                                        )}
                                    </TabsContent>
                                ))}
                            </Tabs>
                        </div>

                        {/* Network graph */}
                        <div className="xl:col-span-1">
                            {loading || !author ? (
                                <div className="surface rounded-md p-4 space-y-3">
                                    <div className="skeleton h-3 w-32" />
                                    <div className="skeleton h-[380px] w-full" />
                                </div>
                            ) : (
                                <NetworkGraph
                                    author={author}
                                    neighborhood={neighborhood}
                                />
                            )}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
