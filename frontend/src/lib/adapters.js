/**
 * Map FastAPI payloads → shapes the existing UI components expect.
 */

function hIndexFromCounts(counts) {
    const sorted = [...counts].sort((a, b) => b - a);
    let h = 0;
    for (let i = 0; i < sorted.length; i++) {
        if (sorted[i] >= i + 1) h = i + 1;
        else break;
    }
    return h;
}

/** GET /api/stats → Topbar datasetStats shape */
export function adaptStats(raw) {
    const range = raw.year_range || raw.yearRange || [2000, 2025];
    return {
        papers: raw.papers ?? 0,
        authors: raw.authors ?? 0,
        citations: raw.citations ?? 0,
        yearRange: range,
        lastIngestedAt:
            raw.last_ingested_at ||
            raw.lastIngestedAt ||
            new Date().toISOString(),
    };
}

/** Author search hit → suggestion / selection stub */
export function adaptAuthorSearchHit(hit) {
    return {
        id: hit.id,
        name: hit.name || "",
        affiliation: hit.org || "—",
        totalPapers: hit.paper_count ?? 0,
        totalCitations: 0,
        hIndex: 0,
        researchAreas: [],
        coAuthorIds: [],
    };
}

function adaptPaper(p, { citingTitle } = {}) {
    return {
        id: p.id,
        title: p.title || "",
        year: p.year,
        venue: p.venue || "",
        citationCount: p.citation_count_by_2024 ?? p.citationCount ?? 0,
        citingWhichPaperTitle: citingTitle || p.citingWhichPaperTitle,
        citingWhichPaperId: p.cites_paper_ids?.[0],
    };
}

/**
 * Merge author detail + neighborhood into the Author + paperBundle the UI uses.
 */
export function adaptAuthorDetail(detail, neighborhood) {
    const authoredRaw = detail.papers?.items || detail.papers || [];
    const citedByRaw = detail.cited_by?.items || detail.cited_by || [];
    const refsRaw = detail.references?.items || detail.references || [];

    const titleById = Object.fromEntries(
        authoredRaw.map((p) => [p.id, p.title || ""]),
    );

    const authored = authoredRaw
        .map((p) => adaptPaper(p))
        .sort((a, b) => (b.citationCount || 0) - (a.citationCount || 0));

    const citedBy = citedByRaw.map((p) => {
        const firstId = (p.cites_paper_ids || [])[0];
        return adaptPaper(p, {
            citingTitle: firstId ? titleById[firstId] || firstId : undefined,
        });
    });

    const references = refsRaw.map((p) => adaptPaper(p));

    const citeCounts = authored.map((p) => p.citationCount || 0);
    const totalCitations = citeCounts.reduce((s, n) => s + n, 0);

    const coAuthorIds = (neighborhood?.nodes || [])
        .filter(
            (n) =>
                n.type === "author" &&
                n.id !== detail.id,
        )
        .map((n) => n.id);

    const author = {
        id: detail.id,
        name: detail.name || "",
        affiliation: detail.org || "—",
        totalPapers:
            detail.papers?.total_count ?? authored.length,
        totalCitations,
        hIndex: hIndexFromCounts(citeCounts),
        researchAreas: [],
        coAuthorIds,
    };

    return {
        author,
        paperBundle: {
            authored,
            citedBy,
            references,
            totals: {
                authored: detail.papers?.total_count ?? authored.length,
                "cited-by": detail.cited_by?.total_count ?? citedBy.length,
                references:
                    detail.references?.total_count ?? references.length,
            },
        },
        neighborhood: neighborhood || { nodes: [], edges: [] },
    };
}

/** Predictions list → scatter/table points */
export function adaptPredictionPoints(rows) {
    return (rows || []).map((r) => ({
        paperId: r.paper_id,
        title: r.title || "",
        year: r.year,
        venue: r.venue || "",
        predicted: Number(r.predicted_growth) || 0,
        actual: Number(r.actual_growth) || 0,
        isOutlier: Boolean(r.is_outlier),
    }));
}

/** Metrics endpoint → MetricCards shape */
export function adaptMetrics(m) {
    return {
        mae: Number(m.mae) || 0,
        r2: Number(m.r2) || 0,
        n: Number(m.val_count) || 0,
        classifier_auc: m.classifier_auc,
        classifier_precision: m.classifier_precision,
        classifier_recall: m.classifier_recall,
        classifier_f1: m.classifier_f1,
    };
}
