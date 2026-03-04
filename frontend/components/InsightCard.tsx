"use client";

import type { InsightResult } from "./QueryPanel";

type InsightCardProps = {
  result: InsightResult;
};

function ConfidenceBar({ score }: { score: number }) {
  const pct = Math.min(100, Math.max(0, score));
  const color =
    pct >= 70 ? "bg-emerald-500" : pct >= 40 ? "bg-amber-500" : "bg-slate-500";
  return (
    <div className="flex items-center gap-2">
      <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-700">
        <div
          className={`h-full rounded-full transition-all ${color}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="w-8 text-right text-sm font-medium text-slate-400">
        {pct}%
      </span>
    </div>
  );
}

export function InsightCard({ result }: InsightCardProps) {
  return (
    <div className="rounded-lg border border-slate-600 bg-slate-900/80 p-4">
      <div className="mb-4 flex items-center justify-between border-b border-slate-700 pb-3">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Insight
        </span>
        {result.sources_used != null && result.sources_used > 0 && (
          <span className="text-xs text-slate-500">
            {result.sources_used} row(s) used
          </span>
        )}
      </div>
      <div className="space-y-4">
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase text-slate-500">
            Explanation
          </h4>
          <p className="text-sm text-slate-200">{result.explanation}</p>
        </div>
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase text-slate-500">
            Key insight
          </h4>
          <p className="text-sm font-medium text-sky-200">{result.key_insight}</p>
        </div>
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase text-slate-500">
            Suggested action
          </h4>
          <p className="text-sm text-slate-300">{result.suggested_action}</p>
        </div>
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase text-slate-500">
            Confidence
          </h4>
          <ConfidenceBar score={result.confidence_score} />
        </div>
      </div>
    </div>
  );
}
