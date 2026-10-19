import { useEffect, useState } from "react";

/**
 * Generic fetch hook: { data, loading, error, reload }.
 * @param {() => Promise<T>} fetcher
 * @param {any[]} deps
 */
export function useApi(fetcher, deps = []) {
    const [data, setData] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);
    const [tick, setTick] = useState(0);

    useEffect(() => {
        let cancelled = false;
        setLoading(true);
        setError(null);

        // Skip AbortController on unmount — Strict Mode remounts abort in-flight
        // fetches and CRA surfaces "signal is aborted without reason" overlays.
        Promise.resolve()
            .then(() => fetcher(/* signal */ undefined))
            .then((result) => {
                if (!cancelled) {
                    setData(result);
                    setLoading(false);
                }
            })
            .catch((err) => {
                if (cancelled || err?.name === "AbortError") return;
                if (!cancelled) {
                    setError(
                        err?.message ||
                            "Backend unavailable — is the FastAPI server running?",
                    );
                    setData(null);
                    setLoading(false);
                }
            });

        return () => {
            cancelled = true;
        };
    }, [...deps, tick]);

    return {
        data,
        loading,
        error,
        reload: () => setTick((t) => t + 1),
    };
}
