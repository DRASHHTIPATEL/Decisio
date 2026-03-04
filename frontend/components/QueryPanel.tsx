"use client";

import { useState } from "react";
import axios from "axios";
import { InsightCard } from "./InsightCard";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type InsightResult = {
  explanation: string;
  key_insight: string;
  suggested_action: string;
  confidence_score: number;
  sources_used?: number;
};

type QueryPanelProps = {
  hasData: boolean;
};

export function QueryPanel({ hasData }: QueryPanelProps) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<InsightResult | null>(null);

  const submit = async () => {
    const q = query.trim();
    if (!q) return;
    if (!hasData) {
      setError("Upload a CSV first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const { data } = await axios.post<InsightResult>(`${API_BASE}/query`, {
        query: q,
      });
      setResult(data);
    } catch (err: unknown) {
      const msg =
        axios.isAxiosError(err) && err.response?.data?.detail
          ? String(err.response.data.detail)
          : "Query failed. Is the backend running?";
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-800/50 p-6">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-400">
        Ask about your data
      </h3>
      <div className="flex flex-col gap-3 sm:flex-row">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && submit()}
          placeholder="e.g. What are the main trends in revenue?"
          className="flex-1 rounded-lg border border-slate-600 bg-slate-900 px-4 py-2.5 text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500"
          disabled={!hasData || loading}
        />
        <button
          type="button"
          onClick={submit}
          disabled={!query.trim() || !hasData || loading}
          className="rounded-lg bg-sky-600 px-5 py-2.5 font-medium text-white transition-colors hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Thinking…" : "Ask"}
        </button>
      </div>
      {error && (
        <p className="mt-2 text-sm text-red-400" role="alert">
          {error}
        </p>
      )}
      {result && (
        <div className="mt-4">
          <InsightCard result={result} />
        </div>
      )}
    </div>
  );
}
