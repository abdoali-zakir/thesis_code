/**
 * Thin fetch client for the FastAPI backend.
 * CRA: set REACT_APP_API_BASE_URL (default http://localhost:8000).
 */

const DEFAULT_BASE = "http://localhost:8000";

export const API_BASE =
    (typeof process !== "undefined" &&
        process.env.REACT_APP_API_BASE_URL &&
        process.env.REACT_APP_API_BASE_URL.replace(/\/$/, "")) ||
    DEFAULT_BASE;

/** Frontend toggle keys → backend model ids */
export const MODEL_API_IDS = {
    rf: "baseline_stageBC",
    gnn: "gnn",
};

export class ApiError extends Error {
    constructor(message, { status = 0, path = "" } = {}) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.path = path;
    }
}

async function request(path, { signal } = {}) {
    const url = `${API_BASE}${path}`;
    let res;
    try {
        res = await fetch(url, {
            signal,
            headers: { Accept: "application/json" },
        });
    } catch (err) {
        // Swallow abort noise (should be rare — callers skip abort-on-unmount).
        if (err?.name === "AbortError") {
            return new Promise(() => {});
        }
        throw new ApiError(
            "Backend unavailable — is the FastAPI server running?",
            { path },
        );
    }
    if (!res.ok) {
        let detail = "";
        try {
            const body = await res.json();
            detail = body?.detail ? `: ${body.detail}` : "";
        } catch {
            /* ignore */
        }
        throw new ApiError(
            `Backend error ${res.status}${detail}`,
            { status: res.status, path },
        );
    }
    return res.json();
}

export const api = {
    health: (opts) => request("/api/health", opts),
    listModels: (opts) => request("/api/models", opts),
    stats: (opts) => request("/api/stats", opts),
    searchAuthors: (q, limit = 10, opts) =>
        request(
            `/api/authors/search?q=${encodeURIComponent(q)}&limit=${limit}`,
            opts,
        ),
    authorDetail: (id, opts) =>
        request(`/api/authors/${encodeURIComponent(id)}`, opts),
    authorNeighborhood: (id, opts) =>
        request(
            `/api/authors/${encodeURIComponent(id)}/neighborhood`,
            opts,
        ),
    modelMetrics: (uiKey, opts) => {
        const mid = MODEL_API_IDS[uiKey] || uiKey;
        return request(`/api/models/${encodeURIComponent(mid)}/metrics`, opts);
    },
    modelPredictions: (uiKey, limit = 300, opts) => {
        const mid = MODEL_API_IDS[uiKey] || uiKey;
        return request(
            `/api/models/${encodeURIComponent(mid)}/predictions?limit=${limit}`,
            opts,
        );
    },
};
