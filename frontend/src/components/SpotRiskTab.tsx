import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { OptimizeResponse } from "../types";
import { KpiCard } from "./KpiCard";

interface SpotRiskTabProps {
  data: OptimizeResponse;
}

export function SpotRiskTab({ data }: SpotRiskTabProps) {
  const { summary, schedule, spot_ranking, spot_az_allocations = [] } = data;

  const spotSeries = useMemo(
    () =>
      schedule.map((s) => {
        const d = new Date(s.timestamp);
        return {
          hour: `${String(d.getUTCHours()).padStart(2, "0")}:00`,
          p50: s.spot_price_assumed,
          riskAdjusted: s.spot_price_risk_adjusted,
          p95: s.spot_price_p95,
        };
      }),
    [schedule]
  );

  const rankingChart = useMemo(
    () =>
      spot_ranking.map((r) => ({
        pool: `${r.instance_type} (${r.availability_zone})`,
        median: r.spot_median,
        riskAdjusted: r.risk_adjusted_spot_price,
        p95: r.spot_p95,
      })),
    [spot_ranking]
  );

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Selected Optimal Target"
          value={summary.selected_instance_type}
          sublabel={summary.selected_availability_zone}
          tone="blue"
        />
        <KpiCard
          label="Spot Forecaster"
          value={summary.spot_forecast_method === "xgboost_quantile" ? "XGB Quantile" : "Trailing Fallback"}
          sublabel={summary.spot_forecast_method}
          tone={summary.spot_forecast_method === "xgboost_quantile" ? "teal" : "neutral"}
        />
        <KpiCard
          label="Spot CV MAE vs Baseline"
          value={summary.spot_cv_mae_model !== null ? `$${summary.spot_cv_mae_model.toFixed(4)}` : "N/A"}
          sublabel={
            summary.spot_cv_mae_baseline !== null
              ? `Baseline $${summary.spot_cv_mae_baseline.toFixed(4)}`
              : "Short-history fallback"
          }
        />
        <KpiCard
          label="p95 Empirical Coverage"
          value={summary.spot_cv_p95_coverage !== null ? `${(summary.spot_cv_p95_coverage * 100).toFixed(1)}%` : "N/A"}
          sublabel={`Economic cutoff $${summary.cutoff_price_threshold.toFixed(4)}/hr`}
          tone="amber"
        />
      </div>

      {/* 24h Hourly Spot Price & Cutoff */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-base font-bold text-slate-900 dark:text-white">
          24-Hour Spot Price Forecast &amp; Economic Cutoff Threshold
        </h2>
        <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
          When risk-adjusted Spot exceeds ${summary.cutoff_price_threshold.toFixed(4)}/hr, Spot drops to 0 for that hour.
        </p>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={spotSeries} margin={{ top: 10, right: 16, left: 4, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="hour" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={16} />
              <YAxis tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11, fill: "#475569" }} width={54} />
              <Tooltip
                formatter={(val: number) => `$${val.toFixed(5)}/hr`}
                contentStyle={{
                  backgroundColor: "#0F172A",
                  border: "none",
                  borderRadius: "8px",
                  color: "#F8FAFC",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Line type="monotone" dataKey="p50" name="Expected p50 Spot" stroke="#0D9488" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line
                type="monotone"
                dataKey="riskAdjusted"
                name="Risk-Adjusted Spot"
                stroke="#D97706"
                strokeWidth={2.5}
                dot={{ r: 2 }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="p95"
                name="p95 Spike Envelope"
                stroke="#DC2626"
                strokeDasharray="4 4"
                strokeWidth={1.8}
                dot={false}
                isAnimationActive={false}
              />
              <ReferenceLine
                y={summary.cutoff_price_threshold}
                stroke="#DC2626"
                strokeDasharray="6 4"
                label={{
                  value: `Cutoff $${summary.cutoff_price_threshold.toFixed(4)}`,
                  position: "insideTopLeft",
                  fill: "#DC2626",
                  fontSize: 11,
                  fontWeight: 600,
                }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Multi-AZ Diversification Allocation */}
      {spot_az_allocations.length > 1 ? (
        <section className="rounded-xl border border-teal-200 bg-teal-50/40 p-5 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Multi-AZ Spot Diversification Portfolio ({spot_az_allocations.length} AZs)
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400">
                Splits Spot burst across lowest risk-adjusted AZ pools (max 60% per AZ) to dampen synchronized Spot spikes.
              </p>
            </div>
            <span className="rounded-md bg-teal-600 px-2.5 py-1 text-xs font-semibold text-white">
              Diversified Active
            </span>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {spot_az_allocations.map((alloc) => (
              <div
                key={`${alloc.instance_type}-${alloc.availability_zone}`}
                className="rounded-lg border border-teal-200 bg-white p-3.5 dark:border-teal-800/60 dark:bg-slate-900"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-slate-900 dark:text-white">
                    {alloc.instance_type} · {alloc.availability_zone}
                  </span>
                  <span className="rounded bg-teal-100 px-2 py-0.5 text-xs font-bold text-teal-800 dark:bg-teal-900/50 dark:text-teal-300">
                    {alloc.share_pct.toFixed(1)}%
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] tabular-nums text-slate-600 dark:text-slate-400">
                  Median ${alloc.spot_median.toFixed(5)} · p95 ${alloc.spot_p95.toFixed(5)} · Risk-adj ${alloc.risk_adjusted_spot_price.toFixed(5)}
                </p>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {/* Candidate Ranking Chart & Table */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-base font-bold text-slate-900 dark:text-white">
          Per-Instance-Type &amp; Availability Zone Candidate Ranking
        </h2>
        <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
          Ranked by risk-adjusted discount vs. regional On-Demand pricing (median + risk_weight × (p95 − median)).
        </p>

        {spot_ranking.length === 0 ? (
          <p className="rounded-lg bg-slate-50 p-4 text-sm text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            No granular Spot candidates available for this region yet. Refresh mock telemetry to populate Spot pools.
          </p>
        ) : (
          <div className="space-y-5">
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rankingChart} layout="vertical" margin={{ top: 6, right: 20, left: 24, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                  <XAxis type="number" tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11, fill: "#475569" }} />
                  <YAxis type="category" dataKey="pool" width={150} tick={{ fontSize: 11, fill: "#334155" }} />
                  <Tooltip
                    formatter={(val: number) => `$${val.toFixed(5)}/hr`}
                    contentStyle={{
                      backgroundColor: "#0F172A",
                      border: "none",
                      borderRadius: "8px",
                      color: "#F8FAFC",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar dataKey="median" name="Spot Median" fill="#0D9488" isAnimationActive={false} />
                  <Bar dataKey="riskAdjusted" name="Risk-Adjusted" fill="#D97706" isAnimationActive={false} />
                  <Bar dataKey="p95" name="p95 Spike" fill="#DC2626" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
                <thead className="bg-slate-50 dark:bg-slate-800/70">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Instance Type</th>
                    <th className="px-3 py-2 text-left font-semibold">Availability Zone</th>
                    <th className="px-3 py-2 text-right font-semibold">Spot Median</th>
                    <th className="px-3 py-2 text-right font-semibold">Spot p95</th>
                    <th className="px-3 py-2 text-right font-semibold">Risk-Adjusted</th>
                    <th className="px-3 py-2 text-right font-semibold">Spike Rate</th>
                    <th className="px-3 py-2 text-right font-semibold">On-Demand</th>
                    <th className="px-3 py-2 text-right font-semibold">Discount</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {spot_ranking.map((c) => {
                    const isWinner =
                      c.instance_type === summary.selected_instance_type &&
                      c.availability_zone === summary.selected_availability_zone;
                    return (
                      <tr
                        key={`${c.instance_type}-${c.availability_zone}`}
                        className={isWinner ? "bg-blue-50/70 dark:bg-blue-950/30" : ""}
                      >
                        <td className="px-3 py-2 font-semibold">
                          {c.instance_type}{" "}
                          {isWinner ? (
                            <span className="ml-1 rounded bg-blue-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                              ACTIVE
                            </span>
                          ) : null}
                        </td>
                        <td className="px-3 py-2 font-mono">{c.availability_zone}</td>
                        <td className="px-3 py-2 text-right tabular-nums">${c.spot_median.toFixed(5)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">${c.spot_p95.toFixed(5)}</td>
                        <td className="px-3 py-2 text-right font-semibold tabular-nums">
                          ${c.risk_adjusted_spot_price.toFixed(5)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">{c.spike_rate_pct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right tabular-nums">${c.on_demand_price.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right font-semibold tabular-nums text-teal-700 dark:text-teal-400">
                          {c.expected_discount_pct.toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
