import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Play, RotateCcw } from "lucide-react";
import { api } from "../api";
import type { MlopsResponse } from "../types";
import { KpiCard } from "./KpiCard";

interface MlopsTabProps {
  data: MlopsResponse | null;
  onRefresh: () => Promise<void>;
}

const STATUS_STYLE: Record<string, string> = {
  champion: "bg-teal-100 text-teal-800 dark:bg-teal-950 dark:text-teal-300",
  rejected: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300",
  archived: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  rolled_back: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-300",
  candidate: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
};

export function MlopsTab({ data, onRefresh }: MlopsTabProps) {
  const [busyAction, setBusyAction] = useState<"retrain" | "rollback" | null>(null);
  const [actionBanner, setActionBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  if (!data) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
        Loading MLOps registry and drift telemetry...
      </div>
    );
  }

  const activeEntry = data.versions.find((v) => v.version_id === data.active_champion_version);
  const rollbackEvents = data.history.filter((h) => h.action === "rollback");
  const canRollback = data.versions.some((v) => v.status === "archived");
  const drift = data.drift;

  const handleRetrain = async () => {
    setBusyAction("retrain");
    setActionBanner(null);
    try {
      const res = await api.retrain(3, 80);
      await onRefresh();
      setActionBanner({
        kind: "ok",
        text: `Evaluation complete (${res.status}): active champion ${res.champion_before} -> ${res.champion_after}.`,
      });
    } catch (err) {
      setActionBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Retraining failed",
      });
    } finally {
      setBusyAction(null);
    }
  };

  const handleRollback = async () => {
    setBusyAction("rollback");
    setActionBanner(null);
    try {
      const res = await api.rollback();
      await onRefresh();
      setActionBanner({
        kind: "ok",
        text: `Rolled back active champion safely to ${res.restored_version} (${res.model_type}).`,
      });
    } catch (err) {
      setActionBanner({
        kind: "err",
        text: err instanceof Error ? err.message : "Rollback failed",
      });
    } finally {
      setBusyAction(null);
    }
  };

  const chartRuns = data.mlflow_runs.filter((r) => r.cv_mae !== null);

  return (
    <div className="space-y-6">
      {/* Top Registry Summary + Guarded Lifecycle Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            Champion Registry &amp; Promotion Controls
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Strict chronological gates (&ge;3% CV MAE gain, holdout non-regression, beat Naive). Baseline <code>v0001</code> remains immutable.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={handleRetrain}
            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {busyAction === "retrain" ? "Evaluating Challengers..." : "Run Challenger Evaluation"}
          </button>
          <button
            type="button"
            disabled={busyAction !== null || !canRollback}
            onClick={handleRollback}
            title={canRollback ? "Restore previous champion" : "No archived prior champion to roll back to"}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {busyAction === "rollback" ? "Rolling Back..." : "Rollback Champion"}
          </button>
        </div>
      </div>

      {actionBanner ? (
        <div
          role="status"
          className={`rounded-lg border px-4 py-2.5 text-xs font-semibold ${
            actionBanner.kind === "ok"
              ? "border-teal-200 bg-teal-50 text-teal-900 dark:border-teal-800 dark:bg-teal-950/60 dark:text-teal-200"
              : "border-red-200 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-200"
          }`}
        >
          {actionBanner.text}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Active Champion"
          value={data.active_champion_version}
          sublabel={activeEntry ? activeEntry.model_type.toUpperCase() : undefined}
          tone="teal"
        />
        <KpiCard
          label="Registered Versions"
          value={String(data.versions.length)}
          sublabel={activeEntry ? `SHA ${activeEntry.artifact_sha256.slice(0, 12)}...` : undefined}
        />
        <KpiCard
          label="Last Lifecycle Event"
          value={data.history[0]?.action ?? "none"}
          sublabel={data.history[0]?.version_id}
          tone="blue"
        />
        <KpiCard
          label="Rollbacks Recorded"
          value={String(rollbackEvents.length)}
          sublabel={rollbackEvents[0]?.version_id ?? "None"}
        />
      </div>

      {/* Drift Telemetry */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-base font-bold text-slate-900 dark:text-white">
          Statistical &amp; Residual Drift Telemetry (KS / PSI)
        </h2>
        <p className="mb-4 text-xs text-slate-600 dark:text-slate-400">
          Compares recent 7-day (168h) distribution against earlier baseline (PSI &lt;0.10 stable, 0.10–0.25 monitor, &ge;0.25 drift).
        </p>

        {drift ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <KpiCard
                label="Drift Status"
                value={drift.status.replace("_", " ").toUpperCase()}
                tone={drift.drift_detected ? "red" : drift.status === "warning" ? "amber" : "teal"}
              />
              <KpiCard
                label="CPU KS Statistic"
                value={drift.cpu_drift ? drift.cpu_drift.ks_stat.toFixed(3) : "N/A"}
                sublabel={drift.cpu_drift ? `p=${drift.cpu_drift.ks_pvalue.toFixed(4)}` : undefined}
              />
              <KpiCard
                label="CPU PSI"
                value={drift.cpu_drift ? drift.cpu_drift.psi.toFixed(3) : "N/A"}
                sublabel={drift.cpu_drift ? drift.cpu_drift.psi_level : undefined}
                tone={
                  drift.cpu_drift?.psi_level === "drift"
                    ? "red"
                    : drift.cpu_drift?.psi_level === "warning"
                    ? "amber"
                    : "teal"
                }
              />
              <KpiCard
                label="Rolling Residual Bias"
                value={drift.rolling_bias !== null ? `${drift.rolling_bias >= 0 ? "+" : ""}${drift.rolling_bias.toFixed(2)}%` : "N/A"}
                sublabel={`${drift.evaluated_rows} hrs evaluated`}
              />
            </div>

            {drift.warnings.length > 0 ? (
              <div className="rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-medium text-amber-950 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
                {drift.warnings.join(" ")}
              </div>
            ) : null}
          </div>
        ) : (
          <p className="text-xs text-slate-600 dark:text-slate-400">Drift metrics unavailable without processed history.</p>
        )}
      </section>

      {/* MLflow Chart + Registry Versions */}
      {chartRuns.length > 0 ? (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="mb-3 text-base font-bold text-slate-900 dark:text-white">
            Champion vs Challenger Walk-Forward CV &amp; Holdout MAE
          </h2>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartRuns} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="run_name" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis unit="%" tick={{ fontSize: 11, fill: "#475569" }} width={40} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0F172A",
                    border: "none",
                    borderRadius: "8px",
                    color: "#F8FAFC",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="cv_mae" name="Walk-Forward CV MAE" fill="#2563EB" isAnimationActive={false} />
                <Bar dataKey="test_mae" name="24h Holdout MAE" fill="#0D9488" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      ) : null}

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="mb-3 text-base font-bold text-slate-900 dark:text-white">Model Registry Versions</h2>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
            <thead className="bg-slate-50 dark:bg-slate-800/70">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Version</th>
                <th className="px-3 py-2 text-left font-semibold">Family</th>
                <th className="px-3 py-2 text-left font-semibold">Status</th>
                <th className="px-3 py-2 text-right font-semibold">CV MAE</th>
                <th className="px-3 py-2 text-right font-semibold">Holdout MAE</th>
                <th className="px-3 py-2 text-left font-semibold">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {data.versions.map((v) => (
                <tr key={v.version_id}>
                  <td className="px-3 py-2 font-mono font-bold">{v.version_id}</td>
                  <td className="px-3 py-2 uppercase">{v.model_type}</td>
                  <td className="px-3 py-2">
                    <span className={`inline-flex rounded px-2 py-0.5 text-[11px] font-semibold ${STATUS_STYLE[v.status] ?? ""}`}>
                      {v.status}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{v.cv_mae !== null ? v.cv_mae.toFixed(4) : "—"}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{v.test_mae !== null ? v.test_mae.toFixed(4) : "—"}</td>
                  <td className="px-3 py-2 text-slate-600 dark:text-slate-400">{v.notes || "Seeded baseline"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
