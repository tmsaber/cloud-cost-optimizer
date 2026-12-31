import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TrackingResponse } from "../types";
import { KpiCard } from "./KpiCard";

interface TrackingTabProps {
  data: TrackingResponse | null;
}

export function TrackingTab({ data }: TrackingTabProps) {
  const chartPoints = useMemo(() => {
    if (!data) return [];
    return data.points.map((p) => {
      const d = new Date(p.timestamp);
      return {
        ...p,
        label: `${d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" })} ${String(
          d.getUTCHours()
        ).padStart(2, "0")}:00`,
      };
    });
  }, [data]);

  if (!data || data.runs.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
        No prediction logs found in <code>data/predictions/</code> yet. Run{" "}
        <code>python -m src.pipeline.daily_pipeline</code> to create forecast logs.
      </div>
    );
  }

  const { summary, runs } = data;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard label="Forecast Runs Logged" value={String(summary.total_runs)} />
        <KpiCard label="Backfilled Hours Evaluated" value={String(summary.evaluated_hours)} tone="blue" />
        <KpiCard
          label="Rolling MAE"
          value={summary.rolling_mae !== null ? `${summary.rolling_mae.toFixed(2)}%` : "N/A"}
          sublabel={summary.rolling_mape !== null ? `MAPE ${summary.rolling_mape.toFixed(1)}%` : undefined}
          tone="teal"
        />
        <KpiCard
          label="Rolling Bias"
          value={summary.rolling_bias !== null ? `${summary.rolling_bias >= 0 ? "+" : ""}${summary.rolling_bias.toFixed(2)}%` : "N/A"}
          sublabel="Mean (Actual − Predicted)"
        />
      </div>

      {chartPoints.length > 0 ? (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Backfilled Actuals vs Predicted CPU
            </h2>
            <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
              Out-of-sample hours filled once real telemetry catches up to forecast target timestamps.
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartPoints} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={24} />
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
                  <Line type="monotone" dataKey="actual" name="Actual CPU (%)" stroke="#0F172A" strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
                  <Line
                    type="monotone"
                    dataKey="predicted"
                    name="Predicted CPU (%)"
                    stroke="#2563EB"
                    strokeDasharray="5 4"
                    strokeWidth={2}
                    dot={{ r: 2 }}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Signed Forecast Residuals (Actual − Predicted)
            </h2>
            <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
              Teal bars indicate under-prediction; red bars indicate over-prediction.
            </p>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartPoints} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={24} />
                  <YAxis unit="%" tick={{ fontSize: 11, fill: "#475569" }} width={40} />
                  <Tooltip
                    formatter={(v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}% pts`}
                    contentStyle={{
                      backgroundColor: "#0F172A",
                      border: "none",
                      borderRadius: "8px",
                      color: "#F8FAFC",
                      fontSize: "12px",
                    }}
                  />
                  <ReferenceLine y={0} stroke="#64748B" />
                  <Bar dataKey="residual" name="Residual (% pts)" isAnimationActive={false}>
                    {chartPoints.map((entry, idx) => (
                      <Cell key={idx} fill={entry.residual >= 0 ? "#0D9488" : "#DC2626"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      ) : null}

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="mb-3 text-base font-bold text-slate-900 dark:text-white">Logged Forecast Runs</h2>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
            <thead className="bg-slate-50 dark:bg-slate-800/70">
              <tr>
                <th className="px-3 py-2 text-left font-semibold">Forecast File</th>
                <th className="px-3 py-2 text-right font-semibold">Total Hours</th>
                <th className="px-3 py-2 text-right font-semibold">Backfilled</th>
                <th className="px-3 py-2 text-right font-semibold">MAE (%)</th>
                <th className="px-3 py-2 text-right font-semibold">Bias (%)</th>
                <th className="px-3 py-2 text-right font-semibold">MAPE (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {runs.map((r) => (
                <tr key={r.forecast_file}>
                  <td className="px-3 py-2 font-mono font-semibold">{r.forecast_file}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.total_hours}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.backfilled_hours}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.mae !== null ? r.mae.toFixed(3) : "—"}</td>
                  <td className="px-3 py-2 text-right tabular-nums">
                    {r.bias !== null ? `${r.bias >= 0 ? "+" : ""}${r.bias.toFixed(3)}` : "—"}
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{r.mape_pct !== null ? `${r.mape_pct.toFixed(2)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
