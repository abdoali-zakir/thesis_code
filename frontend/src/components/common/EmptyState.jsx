import React from "react";

/**
 * Intentional, monospace-styled empty state — mirrors a terminal placeholder.
 */
export const EmptyState = ({
    title = "NO_DATA_AVAILABLE",
    description,
    icon = null,
    testId,
    action = null,
}) => {
    return (
        <div
            data-testid={testId}
            className="dashed-empty min-h-[220px] animate-fade-in"
        >
            {icon && (
                <div className="mb-4 text-muted-foreground opacity-70">
                    {icon}
                </div>
            )}
            <div className="font-mono text-xs uppercase tracking-[0.24em] text-muted-foreground">
                {title}
            </div>
            {description && (
                <p className="mt-3 max-w-sm text-sm text-muted-foreground leading-relaxed">
                    {description}
                </p>
            )}
            {action && <div className="mt-5">{action}</div>}
        </div>
    );
};
