import { Activity, DollarSign, ShieldCheck, TrendingDown } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BacktestResponse } from "../types";
import { KpiCard } from "./KpiCard";

interface BacktestTabProps {
  data: BacktestResponse | null;
  loading: boolean;
  windowDays: number;
  onChangeWindowDays: (days: number) => void;
}

export function BacktestTab({
  data,
  loading,
  windowDays,
  onChangeWindowDays,
}: BacktestTabProps) {
  const days = data?.days ?? [];
  const summary = data?.summary;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            Out-of-Sample Rolling FinOps Backtest Simulator
          </h2>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Replays non-overlapping 24h decisions using only past history at each daily origin — verifying realized savings, Spot volatility, and CPU ceiling compliance.
          </p>
        </div>
        <div className="flex items-center gap-1.5" role="group" aria-label="Backtest window days">
          {[7, 14, 30].map((d) => (
            <button
              key={d}
              type="button"
              onClick={() => onChangeWindowDays(d)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                windowDays === d
                  ? "border-blue-600 bg-blue-600 text-white"
                  : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
              }`}
            >
              {d} Days
            </button>
          ))}
        </div>
      </div>

      {loading && !data ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
          Replaying {windowDays}-day rolling schedule against historical telemetry...
        </div>
      ) : summary ? (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              label={`Realized Savings (${summary.days_evaluated}d)`}
              value={`$${summary.total_realized_savings.toFixed(2)}`}
              sublabel={`${summary.realized_savings_pct.toFixed(1)}% vs All On-Demand ($${summary.total_all_on_demand_cost.toFixed(2)})`}
              tone="teal"
              icon={<TrendingDown className="h-4 w-4" />}
            />
            <KpiCard
              label="Realized vs Planned Spend"
              value={`$${summary.total_realized_cost.toFixed(2)}`}
              sublabel={`Planned $${summary.total_planned_cost.toFixed(2)} · p95 Risk $${summary.total_p95_risk_cost.toFixed(2)}`}
              tone="blue"
              icon={<DollarSign className="h-4 w-4" />}
            />
            <KpiCard
              label="CPU Ceiling SLA Breaches"
              value={`${summary.total_sla_breach_hours} / ${summary.total_hours}h`}
              sublabel={`${summary.total_saturation_hours} saturated (>=98%) · ${summary.total_cutoff_hours}h Spot cutoffs`}
              tone={summary.total_sla_breach_hours > 0 ? "amber" : "teal"}
              icon={<ShieldCheck className="h-4 w-4" />}
            />
            <KpiCard
              label="Avg Daily Forecast MAE"
              value={`${summary.avg_daily_mae.toFixed(2)} pp`}
              sublabel={`${data.instance_type} · ${data.availability_zone}`}
              icon={<Activity className="h-4 w-4" />}
            />
          </div>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Daily Realized Spend vs. All On-Demand Baseline
              </h3>
              <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
                Daily ledger across {summary.days_evaluated} evaluated days ({loading ? "updating..." : data.workload}).
              </p>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={days} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={16} />
                    <YAxis tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11, fill: "#475569" }} width={46} />
                    <Tooltip
                      formatter={(val: number) => `$${val.toFixed(2)}`}
                      contentStyle={{
                        backgroundColor: "#0F172A",
                        border: "none",
                        borderRadius: "8px",
                        color: "#F8FAFC",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Line type="monotone" dataKey="all_on_demand_cost" name="All On-Demand ($)" stroke="#2563EB" strokeWidth={2} dot={false} isAnimationActive={false} />
                    <Bar dataKey="realized_optimized_cost" name="Realized Optimized ($)" fill="#0D9488" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Line type="monotone" dataKey="p95_spike_cost" name="p95 Spike Envelope ($)" stroke="#DC2626" strokeDasharray="4 4" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Daily CPU Forecast Error (MAE) &amp; SLA Breach Hours
              </h3>
              <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
                Tracks forecast accuracy alongside hours where realized workload exceeded the target utilization ceiling.
              </p>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={days} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={16} />
                    <YAxis tick={{ fontSize: 11, fill: "#475569" }} width={40} />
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
                    <Bar dataKey="cpu_mae" name="CPU MAE (pp)" fill="#3B82F6" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="sla_breach_hours" name="SLA Breach Hours" fill="#D97706" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h3 className="mb-3 text-sm font-bold text-slate-900 dark:text-white">
              Daily Backtest Audit Ledger
            </h3>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
                <thead className="bg-slate-50 dark:bg-slate-800/70">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Date</th>
                    <th className="px-3 py-2 text-right font-semibold">All On-Demand</th>
                    <th className="px-3 py-2 text-right font-semibold">Realized Spend</th>
                    <th className="px-3 py-2 text-right font-semibold">Savings</th>
                    <th className="px-3 py-2 text-right font-semibold">Spot %</th>
                    <th className="px-3 py-2 text-right font-semibold">Cutoffs</th>
                    <th className="px-3 py-2 text-right font-semibold">SLA Breaches</th>
                    <th className="px-3 py-2 text-right font-semibold">CPU MAE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {days.map((d) => (
                    <tr key={`${d.day_index}-${d.date}`}>
                      <td className="px-3 py-2 font-mono">{d.date}</td>
                      <td className="px-3 py-2 text-right tabular-nums">${d.all_on_demand_cost.toFixed(2)}</td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums">${d.realized_optimized_cost.toFixed(2)}</td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums text-teal-700 dark:text-teal-400">
                        ${d.realized_savings.toFixed(2)} ({d.realized_savings_pct.toFixed(1)}%)
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{d.spot_exposure_pct.toFixed(0)}%</td>
                      <td className="px-3 py-2 text-right tabular-nums">{d.cutoff_hours}h</td>
                      <td className="px-3 py-2 text-right tabular-nums">{d.sla_breach_hours}h</td>
                      <td className="px-3 py-2 text-right tabular-nums">{d.cpu_mae.toFixed(2)} pp</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
