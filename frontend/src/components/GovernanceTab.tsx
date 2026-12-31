import { CheckCircle2, ShieldAlert } from "lucide-react";
import type { GovernanceResponse } from "../types";
import { KpiCard } from "./KpiCard";

interface GovernanceTabProps {
  data: GovernanceResponse | null;
}

export function GovernanceTab({ data }: GovernanceTabProps) {
  if (!data) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
        Loading data contract &amp; provenance audit...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div
        className={`flex items-center gap-3 rounded-xl border p-4 text-sm font-semibold ${
          data.passed
            ? "border-teal-200 bg-teal-50 text-teal-900 dark:border-teal-800 dark:bg-teal-950/60 dark:text-teal-200"
            : "border-red-200 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-200"
        }`}
      >
        {data.passed ? <CheckCircle2 className="h-5 w-5 shrink-0" /> : <ShieldAlert className="h-5 w-5 shrink-0" />}
        <span>
          {data.passed
            ? "Data Contract Validation: PASSED (0 schema or leakage violations)"
            : `Data Contract Validation: FAILED (${data.errors.join("; ")})`}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard label="Contract Status" value={data.passed ? "PASSED" : "FAILED"} tone={data.passed ? "teal" : "red"} />
        <KpiCard label="Hourly Observations" value={String(data.observations)} />
        <KpiCard label="Known Exog Features" value={String(data.known_columns)} tone="blue" />
        <KpiCard label="Leakage-Guarded Columns" value={String(data.guarded_columns)} tone="amber" />
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="mb-3 text-base font-bold text-slate-900 dark:text-white">
          Active Data &amp; Pricing Provenance
        </h2>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {data.provenance.map((p) => (
            <div key={p.component} className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-800/60">
              <div className="text-xs font-semibold text-slate-600 dark:text-slate-400">{p.component}</div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">{p.source}</div>
              <div className="mt-1 text-xs font-medium text-amber-800 dark:text-amber-300">
                {p.simulated ? "Simulated / Estimated (No Live AWS)" : "Live AWS Verified"}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="mb-3 text-base font-bold text-slate-900 dark:text-white">
          Column Schema &amp; Leakage Classification
        </h2>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
            <thead className="bg-slate-50 dark:bg-slate-800/70">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Column</th>
                <th className="px-3 py-2 text-left font-semibold">Type</th>
                <th className="px-3 py-2 text-left font-semibold">Forecast Availability</th>
                <th className="px-3 py-2 text-right font-semibold">Range</th>
                <th className="px-3 py-2 text-left font-semibold">Governance Rule</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {data.schema.map((col) => (
                <tr key={col.column}>
                  <td className="px-3 py-2 font-mono font-bold">{col.column}</td>
                  <td className="px-3 py-2 font-mono">{col.dtype}</td>
                  <td className="px-3 py-2">
                    <span
                      className={`inline-flex rounded px-2 py-0.5 text-[11px] font-bold ${
                        col.forecast_availability === "KNOWN"
                          ? "bg-teal-100 text-teal-800 dark:bg-teal-950 dark:text-teal-300"
                          : "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-300"
                      }`}
                    >
                      {col.forecast_availability}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums">
                    {col.min !== null || col.max !== null ? `${col.min ?? "—"} .. ${col.max ?? "—"}` : "—"}
                  </td>
                  <td className="px-3 py-2 text-slate-600 dark:text-slate-400">{col.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
