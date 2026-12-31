import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Box, ChevronDown, ChevronUp, Cpu, DollarSign, Download, ShieldAlert, TrendingDown } from "lucide-react";
import { api } from "../api";
import type {
  CompareStrategiesResponse,
  OptimizeRequest,
  OptimizeResponse,
  OptimizeSurfaceResponse,
  SchedulePoint,
} from "../types";
import { KpiCard } from "./KpiCard";

const TradeOff3DSurface = lazy(() => import("./TradeOff3DSurface"));

interface OverviewTabProps {
  data: OptimizeResponse;
  comparison: CompareStrategiesResponse | null;
  config: OptimizeRequest;
  onPatchConfig?: (patch: Partial<OptimizeRequest>) => void;
}

function fmtHour(iso: string): string {
  const d = new Date(iso);
  return `${String(d.getUTCHours()).padStart(2, "0")}:00`;
}

function fmtDateHour(iso: string): string {
  const d = new Date(iso);
  return `${d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" })} ${fmtHour(iso)}`;
}

export function OverviewTab({ data, comparison, config, onPatchConfig }: OverviewTabProps) {
  const [tableOpen, setTableOpen] = useState(false);
  const [tradeoffMode, setTradeoffMode] = useState<"2d" | "3d">("2d");
  const [surfaceData, setSurfaceData] = useState<OptimizeSurfaceResponse | null>(null);
  const [loadingSurface, setLoadingSurface] = useState(false);
  const { summary, observed_tail, schedule } = data;

  useEffect(() => {
    if (tradeoffMode !== "3d") return;
    const controller = new AbortController();
    setLoadingSurface(true);
    api
      .optimizeSurface(config, controller.signal)
      .then((res) => setSurfaceData(res))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
      })
      .finally(() => setLoadingSurface(false));
    return () => controller.abort();
  }, [tradeoffMode, config]);

  const cpuTimeline = useMemo(() => {
    const obs = observed_tail.map((o) => ({
      label: fmtDateHour(o.timestamp),
      observedCpu: o.cpu_avg,
      forecastCpu: null as number | null,
      ciBand: null as [number, number] | null,
      burstCpu: null as number | null,
    }));
    const fc = schedule.map((s) => ({
      label: fmtDateHour(s.timestamp),
      observedCpu: null as number | null,
      forecastCpu: s.cpu_forecast,
      ciBand: [s.cpu_lower, s.cpu_upper] as [number, number],
      burstCpu: summary.burst_headroom_pct > 0 ? s.cpu_with_burst : null,
    }));
    return [...obs, ...fc];
  }, [observed_tail, schedule, summary.burst_headroom_pct]);

  const hourlyData = useMemo(
    () =>
      schedule.map((s) => ({
        hour: fmtHour(s.timestamp),
        reserved: s.reserved_covered_count ?? 0,
        onDemandFlex: s.on_demand_flex_count ?? s.on_demand_count,
        onDemand: s.on_demand_count,
        spot: s.spot_count,
        naiveCost: s.naive_all_on_demand_cost,
        optimizedCost: s.optimized_total_cost,
        p95Cost: s.p95_spike_total_cost,
      })),
    [schedule]
  );

  const downloadCsv = () => {
    if (schedule.length === 0) return;
    const headers = Object.keys(schedule[0]) as Array<keyof SchedulePoint>;
    const csvRows = [
      headers.join(","),
      ...schedule.map((r) => headers.map((h) => String(r[h])).join(",")),
    ];
    const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "provisioning_schedule.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const avgFleet = (summary.avg_on_demand_instances + summary.avg_spot_instances).toFixed(1);

  return (
    <div className="space-y-6">
      {/* Row 1: Primary FinOps KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="24h All On-Demand"
          value={`$${summary.naive_all_on_demand_cost.toFixed(2)}`}
          sublabel="1:1 Interruption Fallback Bound"
          icon={<DollarSign className="h-4 w-4" />}
        />
        <KpiCard
          label="24h Optimized Spend"
          value={`$${summary.optimized_cost.toFixed(2)}`}
          sublabel={`${summary.selected_instance_type} · ${summary.selected_availability_zone}`}
          tone="blue"
          icon={<TrendingDown className="h-4 w-4" />}
        />
        <KpiCard
          label="Expected 24h Savings"
          value={`$${summary.total_savings.toFixed(2)}`}
          sublabel={`${summary.savings_pct.toFixed(1)}% vs On-Demand`}
          tone="teal"
          icon={<TrendingDown className="h-4 w-4" />}
        />
        <KpiCard
          label="Avg Fleet & Spot Mix"
          value={`${avgFleet} inst/hr`}
          sublabel={`${summary.spot_exposure_pct.toFixed(0)}% Spot Exposure`}
          tone="amber"
          icon={<Cpu className="h-4 w-4" />}
        />
      </div>

      {/* Row 2: Risk & Guardrail KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="p95 Spike Cost-at-Risk"
          value={`$${summary.p95_spike_total_cost.toFixed(2)}`}
          sublabel="95th percentile Spot surge"
          tone="red"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <KpiCard
          label="Risk-Adjusted Savings"
          value={`$${summary.risk_adjusted_savings.toFixed(2)}`}
          sublabel="Weighted median/p95 spread"
          tone="teal"
        />
        <KpiCard
          label="Economic Cutoff Hours"
          value={`${summary.economic_cutoff_hours} / ${summary.horizon_hours}`}
          sublabel={`Spot mode: ${summary.spot_forecast_method}`}
          tone={summary.economic_cutoff_hours > 0 ? "amber" : "neutral"}
        />
        <KpiCard
          label="Intra-Hour Burst"
          value={`+${summary.burst_headroom_pct.toFixed(1)}%`}
          sublabel={`Target ceiling ${config.target_utilization_pct}% CPU`}
        />
      </div>

      {/* Full-width 24h CPU Forecast */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              24-Hour CPU Demand Forecast &amp; Utilization Ceiling
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              48h observed actuals leading into {summary.model_spec_label} 24h point forecast, 95% CI, and burst envelope.
            </p>
          </div>
          <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
            Floor: {config.baseline_mode === "lower" ? "95% CI Lower" : "Point Forecast"}
          </span>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={cpuTimeline} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={28} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#475569" }} width={42} />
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
              <Area
                type="monotone"
                dataKey="ciBand"
                name="95% Confidence Band"
                stroke="none"
                fill="#3B82F6"
                fillOpacity={0.16}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="observedCpu"
                name="Observed CPU (%)"
                stroke="#0F172A"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="forecastCpu"
                name="Point Forecast (%)"
                stroke="#2563EB"
                strokeWidth={2.5}
                dot={{ r: 2 }}
                isAnimationActive={false}
              />
              {summary.burst_headroom_pct > 0 ? (
                <Line
                  type="monotone"
                  dataKey="burstCpu"
                  name={`Forecast + Burst (+${summary.burst_headroom_pct.toFixed(1)}%)`}
                  stroke="#D97706"
                  strokeDasharray="4 4"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              ) : null}
              <ReferenceLine
                y={config.target_utilization_pct}
                stroke="#DC2626"
                strokeDasharray="6 4"
                label={{
                  value: `Ceiling ${config.target_utilization_pct}%`,
                  position: "insideTopLeft",
                  fill: "#DC2626",
                  fontSize: 11,
                  fontWeight: 600,
                }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Two-column Dispatch & Cost Envelope */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            Hourly Fleet Dispatch (On-Demand Floor vs Spot Burst)
          </h2>
          <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
            Respects ASG bounds ({config.min_instances}–{config.max_instances ?? "∞"}) and {Math.round(config.max_spot_fraction * 100)}% Spot cap.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={hourlyData} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="hour" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={16} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#475569" }} width={34} />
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
                {config.reserved_instances > 0 ? (
                  <>
                    <Bar dataKey="reserved" stackId="fleet" name="Savings Plan Floor" fill="#0D9488" isAnimationActive={false} />
                    <Bar dataKey="onDemandFlex" stackId="fleet" name="On-Demand Flex" fill="#2563EB" isAnimationActive={false} />
                  </>
                ) : (
                  <Bar dataKey="onDemand" stackId="fleet" name="On-Demand Floor" fill="#2563EB" isAnimationActive={false} />
                )}
                <Bar dataKey="spot" stackId="fleet" name="Spot Burst" fill="#D97706" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <ReferenceLine y={config.min_instances} stroke="#64748B" strokeDasharray="3 3" />
                {config.max_instances ? (
                  <ReferenceLine y={config.max_instances} stroke="#DC2626" strokeDasharray="5 4" />
                ) : null}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            Hourly Cost Envelope &amp; p95 Spike Risk
          </h2>
          <p className="mb-3 text-xs text-slate-600 dark:text-slate-400">
            Compares All-On-Demand fallback against Expected Optimized spend and p95 Spot spike scenario.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={hourlyData} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="hour" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={16} />
                <YAxis tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11, fill: "#475569" }} width={46} />
                <Tooltip
                  formatter={(val: number) => `$${val.toFixed(4)}`}
                  contentStyle={{
                    backgroundColor: "#0F172A",
                    border: "none",
                    borderRadius: "8px",
                    color: "#F8FAFC",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line
                  type="monotone"
                  dataKey="naiveCost"
                  name="All On-Demand ($/hr)"
                  stroke="#2563EB"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="optimizedCost"
                  name="Expected Optimized ($/hr)"
                  stroke="#0D9488"
                  strokeWidth={2.5}
                  fill="#0D9488"
                  fillOpacity={0.14}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="p95Cost"
                  name="p95 Spike Risk ($/hr)"
                  stroke="#DC2626"
                  strokeDasharray="4 4"
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Side-by-Side Strategy Comparison */}
      {comparison && comparison.strategies.length > 0 ? (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Strategy Trade-Off Comparison (Same 24h Forecast)
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400">
                Compare expected savings, Spot exposure, and p95 spike risk across strategies before applying changes.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => setTradeoffMode("2d")}
                  className={`rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                    tradeoffMode === "2d"
                      ? "bg-white text-slate-900 shadow-sm dark:bg-slate-900 dark:text-white"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-300"
                  }`}
                >
                  Presets Chart
                </button>
                <button
                  type="button"
                  onClick={() => setTradeoffMode("3d")}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                    tradeoffMode === "3d"
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-300"
                  }`}
                >
                  <Box className="h-3.5 w-3.5" />
                  3D Trade-Off Explorer
                </button>
              </div>
              <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                {comparison.selected_instance_type} · {comparison.selected_availability_zone}
              </span>
            </div>
          </div>

          {tradeoffMode === "3d" ? (
            loadingSurface && !surfaceData ? (
              <div className="rounded-xl bg-slate-50 p-8 text-center text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                Evaluating 7×7 Pareto guardrail surface...
              </div>
            ) : surfaceData ? (
              <Suspense
                fallback={
                  <div className="rounded-xl bg-slate-50 p-8 text-center text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    Loading 3D Trade-Off Explorer...
                  </div>
                }
              >
                <TradeOff3DSurface
                  data={surfaceData}
                  config={config}
                  onApplyPoint={(frac, util) =>
                    onPatchConfig?.({
                      max_spot_fraction: frac,
                      target_utilization_pct: util,
                    })
                  }
                />
              </Suspense>
            ) : null
          ) : (
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-5">
            <div className="h-64 xl:col-span-2">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparison.strategies} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#475569" }} />
                  <YAxis tickFormatter={(v) => `$${v}`} tick={{ fontSize: 11, fill: "#475569" }} width={42} />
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
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="optimized_cost" name="Optimized ($)" fill="#2563EB" isAnimationActive={false} />
                  <Bar dataKey="p95_spike_total_cost" name="p95 Risk ($)" fill="#DC2626" isAnimationActive={false} />
                  <Bar dataKey="total_savings" name="Savings ($)" fill="#0D9488" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto xl:col-span-3">
              <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
                <thead className="bg-slate-50 dark:bg-slate-800/70">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold">Strategy</th>
                    <th className="px-3 py-2 text-right font-semibold">Optimized</th>
                    <th className="px-3 py-2 text-right font-semibold">Savings</th>
                    <th className="px-3 py-2 text-right font-semibold">p95 Risk</th>
                    <th className="px-3 py-2 text-right font-semibold">Spot %</th>
                    <th className="px-3 py-2 text-right font-semibold">Cutoffs</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {comparison.strategies.map((s) => (
                    <tr key={s.name} className={s.name === "Current Custom" ? "bg-blue-50/70 dark:bg-blue-950/30" : ""}>
                      <td className="px-3 py-2">
                        <div className="font-semibold text-slate-900 dark:text-white">{s.name}</div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400">{s.description}</div>
                      </td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums">${s.optimized_cost.toFixed(2)}</td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums text-teal-700 dark:text-teal-400">
                        ${s.total_savings.toFixed(2)} ({s.savings_pct.toFixed(1)}%)
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums text-red-700 dark:text-red-400">
                        ${s.p95_spike_total_cost.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{s.spot_exposure_pct.toFixed(0)}%</td>
                      <td className="px-3 py-2 text-right tabular-nums">{s.economic_cutoff_hours} / 24</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          )}
        </section>
      ) : null}

      {/* Expandable 24-Hour Schedule Table + Export */}
      <section className="rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-4">
          <button
            type="button"
            onClick={() => setTableOpen((v) => !v)}
            className="inline-flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white"
          >
            {tableOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            24-Hour Dispatch Schedule Table ({schedule.length} hours)
          </button>
          <button
            type="button"
            onClick={downloadCsv}
            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
          >
            <Download className="h-3.5 w-3.5" />
            Export Schedule CSV
          </button>
        </div>

        {tableOpen ? (
          <div className="overflow-x-auto border-t border-slate-200 dark:border-slate-800">
            <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
              <thead className="bg-slate-50 dark:bg-slate-800/70">
                <tr>
                  <th className="px-3 py-2 text-left font-semibold text-slate-700 dark:text-slate-300">Hour (UTC)</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">CPU %</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">On-Demand</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">Spot</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">Spot $/hr</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">Optimized $</th>
                  <th className="px-3 py-2 text-right font-semibold text-slate-700 dark:text-slate-300">Savings $</th>
                  <th className="px-3 py-2 text-left font-semibold text-slate-700 dark:text-slate-300">Allocation Mode</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {schedule.map((r) => (
                  <tr key={r.timestamp} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                    <td className="whitespace-nowrap px-3 py-2 font-mono text-slate-900 dark:text-slate-100">
                      {fmtDateHour(r.timestamp)}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">{r.cpu_forecast.toFixed(1)}%</td>
                    <td className="px-3 py-2 text-right font-semibold tabular-nums text-blue-700 dark:text-blue-400">
                      {r.on_demand_count}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold tabular-nums text-amber-700 dark:text-amber-400">
                      {r.spot_count}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">${r.spot_price_assumed.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right tabular-nums">${r.optimized_total_cost.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right font-semibold tabular-nums text-teal-700 dark:text-teal-400">
                      ${r.savings.toFixed(4)}
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className={`inline-flex rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                          r.allocation_mode === "economic_cutoff_on_demand"
                            ? "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300"
                            : "bg-teal-100 text-teal-800 dark:bg-teal-950 dark:text-teal-300"
                        }`}
                      >
                        {r.allocation_mode}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>
    </div>
  );
}
