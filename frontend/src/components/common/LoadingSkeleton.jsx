import React from "react";

export const SkeletonBar = ({ className = "" }) => (
    <div className={`skeleton h-3 ${className}`} />
);

export const SkeletonCard = ({ lines = 3, className = "" }) => (
    <div className={`surface p-4 rounded-md space-y-3 ${className}`}>
        <SkeletonBar className="w-2/3 h-4" />
        {Array.from({ length: lines }).map((_, i) => (
            <SkeletonBar
                key={i}
                className={`h-3 ${i === lines - 1 ? "w-1/3" : "w-full"}`}
            />
        ))}
    </div>
);

export const SkeletonRow = () => (
    <div className="flex items-center justify-between border-b border-border py-3 px-4">
        <div className="flex-1 space-y-2 pr-8">
            <SkeletonBar className="w-4/5 h-3.5" />
            <SkeletonBar className="w-1/3 h-3" />
        </div>
        <SkeletonBar className="w-12 h-3" />
    </div>
);

export const SkeletonKPIGrid = ({ count = 4 }) => (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-px bg-border border border-border rounded-md overflow-hidden">
        {Array.from({ length: count }).map((_, i) => (
            <div key={i} className="bg-card p-5 space-y-3">
                <SkeletonBar className="w-16 h-2.5" />
                <SkeletonBar className="w-24 h-8" />
            </div>
        ))}
    </div>
);
