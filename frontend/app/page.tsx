"use client";

import { useState } from "react";
import { FileUpload, type UploadResult } from "@/components/FileUpload";
import { QueryPanel } from "@/components/QueryPanel";

export default function Dashboard() {
  const [uploadResult, setUploadResult] = useState<UploadResult>(null);
  const [uploadError, setUploadError] = useState("");

  return (
    <div className="min-h-screen bg-slate-950">
      <header className="border-b border-slate-800 bg-slate-900/50 px-4 py-4 sm:px-6">
        <h1 className="text-xl font-semibold tracking-tight text-white">
          Decisio
        </h1>
        <p className="mt-0.5 text-sm text-slate-400">
          Decision Intelligence
        </p>
      </header>

      <main className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        {uploadError && (
          <div
            className="mb-4 rounded-lg border border-red-800/50 bg-red-950/30 px-4 py-3 text-sm text-red-300"
            role="alert"
          >
            {uploadError}
          </div>
        )}

        <section className="mb-8">
          <FileUpload
            onUploadComplete={setUploadResult}
            onError={setUploadError}
          />
          {uploadResult && (
            <p className="mt-2 text-sm text-slate-500">
              Indexed {uploadResult.rows} rows
              {uploadResult.anomalies?.length
                ? ` · ${uploadResult.anomalies.length} potential anomaly(ies) detected`
                : ""}
            </p>
          )}
        </section>

        <section>
          <QueryPanel hasData={uploadResult != null && uploadResult.rows > 0} />
        </section>
      </main>
    </div>
  );
}
