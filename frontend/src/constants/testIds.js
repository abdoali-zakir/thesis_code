// Central registry of data-testid values used across the app.

export const LAYOUT = {
    sidebar: "sidebar",
    sidebarNavAuthors: "sidebar-nav-authors",
    sidebarNavPredictions: "sidebar-nav-predictions",
    sidebarNavAblation: "sidebar-nav-ablation",
    topbar: "topbar",
    topbarStats: "topbar-dataset-stats",
    topbarDemoBadge: "topbar-demo-badge",
    themeToggle: "topbar-theme-toggle",
};

export const AUTHOR = {
    view: "author-explorer-view",
    searchInput: "author-search-input",
    searchSuggestions: "author-search-suggestions",
    suggestionItem: (id) => `author-suggestion-${id}`,
    clearSelection: "author-clear-selection",
    profile: "author-profile",
    kpiPapers: "author-kpi-papers",
    kpiCitations: "author-kpi-citations",
    kpiHIndex: "author-kpi-hindex",
    kpiAffiliation: "author-kpi-affiliation",
    tabsList: "author-tabs-list",
    tabAuthored: "author-tab-authored",
    tabCitedBy: "author-tab-cited-by",
    tabReferences: "author-tab-references",
    paperRow: (id) => `paper-row-${id}`,
    networkGraph: "author-network-graph",
    emptyState: "author-empty-state",
};

export const PREDICTION = {
    view: "prediction-view",
    metricMae: "metric-mae",
    metricR2: "metric-r2",
    metricAuc: "metric-auc",
    metricF1: "metric-f1",
    metricValidation: "metric-validation-size",
    modelToggle: "model-toggle",
    modelOptionRf: "model-option-rf",
    modelOptionGnn: "model-option-gnn",
    scatterPlot: "scatter-plot",
    scatterPoint: (id) => `scatter-point-${id}`,
    tableRow: (id) => `prediction-row-${id}`,
    sortableHeader: (col) => `sort-${col}`,
    yearSlider: "year-range-slider",
    methodologyNote: "methodology-note",
    predictionTable: "prediction-table",
};
