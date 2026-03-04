"use client";

import { useCallback, useState } from "react";
import axios from "axios";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type UploadResult = {
  rows: number;
  columns: string[];
  anomalies: Array<{ column?: string; index?: number; drop_pct?: number }>;
} | null;

type FileUploadProps = {
  onUploadComplete: (result: UploadResult) => void;
  onError: (message: string) => void;
};

export function FileUpload({ onUploadComplete, onError }: FileUploadProps) {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const doUpload = useCallback(
    async (f: File) => {
      if (!f.name.toLowerCase().endsWith(".csv")) {
        onError("Please select a CSV file.");
        return;
      }
      setLoading(true);
      onError("");
      try {
        const formData = new FormData();
        formData.append("file", f);
        const { data } = await axios.post(`${API_BASE}/upload`, formData, {
          headers: { "Content-Type": "multipart/form-data" },
        });
        onUploadComplete({
          rows: data.rows,
          columns: data.columns || [],
          anomalies: data.anomalies || [],
        });
      } catch (err: unknown) {
        const msg =
          axios.isAxiosError(err) && err.response?.data?.detail
            ? String(err.response.data.detail)
            : "Upload failed. Check that the backend is running and OPENAI_API_KEY is set.";
        onError(msg);
        onUploadComplete(null);
      } finally {
        setLoading(false);
      }
    },
    [onUploadComplete, onError]
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragActive(false);
      const f = e.dataTransfer.files[0];
      if (f) doUpload(f);
    },
    [doUpload]
  );

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(true);
  }, []);

  const onDragLeave = useCallback(() => {
    setDragActive(false);
  }, []);

  const onFileChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const f = e.target.files?.[0];
      if (f) {
        setFile(f);
        doUpload(f);
      }
    },
    [doUpload]
  );

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-800/50 p-6">
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-400">
        Data source
      </h3>
      <label
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 transition-colors ${
          dragActive ? "border-sky-500 bg-sky-500/10" : "border-slate-600 bg-slate-800/50 hover:border-slate-500"
        } ${loading ? "pointer-events-none opacity-70" : ""}`}
      >
        <input
          type="file"
          accept=".csv"
          className="hidden"
          onChange={onFileChange}
          disabled={loading}
        />
        {loading ? (
          <span className="text-slate-400">Indexing…</span>
        ) : (
          <>
            <span className="mb-1 text-slate-300">Drop CSV here or click to upload</span>
            <span className="text-xs text-slate-500">Structured business data</span>
          </>
        )}
      </label>
      {file && !loading && (
        <p className="mt-2 text-xs text-slate-500">Uploaded: {file.name}</p>
      )}
    </div>
  );
}
