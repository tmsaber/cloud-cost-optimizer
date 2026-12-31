import { RotateCcw, SlidersHorizontal } from "lucide-react";
import type { OptimizeRequest, OptionsResponse } from "../types";

interface SidebarControlsProps {
  options: OptionsResponse | null;
  config: OptimizeRequest;
  onChange: (next: OptimizeRequest) => void;
  onReset: () => void;
  open: boolean;
}

const PRESETS: Array<{ name: string; hint: string; patch: Partial<OptimizeRequest> }> = [
  {
    name: "Balanced FinOps",
    hint: "70% ceiling · 65% max Spot",
    patch: {
      target_utilization_pct: 70,
      baseline_mode: "lower",
      max_spot_fraction: 0.65,
      min_spot_discount_pct: 0.05,
      hysteresis_cpu_pct: 3.0,
      burst_headroom_enabled: true,
    },
  },
  {
    name: "Max Savings",
    hint: "75% ceiling · 80% max Spot",
    patch: {
      target_utilization_pct: 75,
      baseline_mode: "lower",
      max_spot_fraction: 0.8,
      min_spot_discount_pct: 0.05,
      hysteresis_cpu_pct: 2.0,
      burst_headroom_enabled: true,
    },
  },
  {
    name: "High Reliability",
    hint: "60% ceiling · Point floor · 35% Spot",
    patch: {
      target_utilization_pct: 60,
      baseline_mode: "point",
      max_spot_fraction: 0.35,
      min_spot_discount_pct: 0.15,
      hysteresis_cpu_pct: 4.0,
      burst_headroom_enabled: true,
    },
  },
];

export function SidebarControls({
  options,
  config,
  onChange,
  onReset,
  open,
}: SidebarControlsProps) {
  if (!open) return null;

  const regions = options?.regions ?? ["us-east-1"];
  const itypes = options?.instance_types ?? ["c5.xlarge", "m5.xlarge"];
  const catalogRate = options?.on_demand_catalog?.[config.region]?.[config.instance_type] ?? 0.17;
  const manualEnabled = config.manual_on_demand_price !== null;

  const update = <K extends keyof OptimizeRequest>(key: K, val: OptimizeRequest[K]) => {
    onChange({ ...config, [key]: val });
  };

  return (
    <aside
      aria-label="FinOps simulator controls"
      className="w-full shrink-0 border-b border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900 lg:w-80 lg:border-b-0 lg:border-r"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-blue-600 dark:text-blue-400" />
          <h2 className="text-sm font-bold uppercase tracking-wide text-slate-900 dark:text-white">
            FinOps Simulator
          </h2>
        </div>
        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
        >
          <RotateCcw className="h-3 w-3" />
          Reset
        </button>
      </div>
      <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
        Interactive what-if guardrails (offline simulation mode).
      </p>

      {/* Workload Replay Source */}
      <div className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
        <label htmlFor="workload-select" className="block text-xs font-bold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          0. Workload Telemetry Source
        </label>
        <select
          id="workload-select"
          value={config.workload}
          onChange={(e) => update("workload", e.target.value)}
          className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        >
          {(options?.workloads ?? [{ id: "mock", label: "Deterministic AWS Simulation (30d)", kind: "mock_simulated", description: "", cached: true }]).map((w) => (
            <option key={w.id} value={w.id}>
              {w.label}
            </option>
          ))}
        </select>
        {options?.workloads?.find((w) => w.id === config.workload)?.description ? (
          <p className="mt-1 text-[11px] leading-snug text-slate-600 dark:text-slate-400">
            {options.workloads.find((w) => w.id === config.workload)?.description}
          </p>
        ) : null}
      </div>

      {/* Quick Presets */}
      <div className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
        <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">
          Quick Strategy Presets
        </span>
        <div className="mt-1.5 grid grid-cols-1 gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.name}
              type="button"
              onClick={() => onChange({ ...config, ...p.patch })}
              className="flex items-center justify-between rounded-lg border border-slate-200 px-2.5 py-1.5 text-left transition hover:border-blue-400 hover:bg-blue-50/50 dark:border-slate-700 dark:hover:border-blue-500 dark:hover:bg-blue-950/30"
            >
              <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                {p.name}
              </span>
              <span className="text-[11px] text-slate-600 dark:text-slate-400">{p.hint}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Compute & Pricing */}
      <div className="mt-5 space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800">
        <h3 className="text-xs font-bold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          1. Compute &amp; Pricing
        </h3>
        <div>
          <label htmlFor="region-select" className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            AWS Region
          </label>
          <select
            id="region-select"
            value={config.region}
            onChange={(e) => update("region", e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {regions.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="itype-select" className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            Instance Type
          </label>
          <select
            id="itype-select"
            value={config.instance_type}
            onChange={(e) => update("instance_type", e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {itypes.map((it) => (
              <option key={it} value={it}>
                {it}
              </option>
            ))}
          </select>
        </div>

        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
          <div className="flex items-center justify-between">
            <label htmlFor="manual-od-toggle" className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Override On-Demand Rate
            </label>
            <input
              id="manual-od-toggle"
              type="checkbox"
              checked={manualEnabled}
              onChange={(e) => update("manual_on_demand_price", e.target.checked ? catalogRate : null)}
              className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
          </div>
          {manualEnabled ? (
            <div className="mt-2">
              <label htmlFor="manual-od-input" className="sr-only">
                Manual On-Demand hourly price USD
              </label>
              <input
                id="manual-od-input"
                type="number"
                min={0.01}
                step={0.005}
                value={config.manual_on_demand_price ?? catalogRate}
                onChange={(e) => update("manual_on_demand_price", Math.max(0.01, Number(e.target.value)))}
                className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1 text-sm tabular-nums text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
              />
            </div>
          ) : (
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
              Catalog rate: <span className="font-semibold tabular-nums">${catalogRate.toFixed(4)}/hr</span>
            </p>
          )}
        </div>
      </div>

      {/* Capacity & Sizing Guardrails */}
      <div className="mt-5 space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800">
        <h3 className="text-xs font-bold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          2. Capacity &amp; Risk Guardrails
        </h3>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="fleet-size-input">Current Fleet Size</label>
            <span className="tabular-nums text-blue-700 dark:text-blue-400">{config.current_fleet_size} inst</span>
          </div>
          <input
            id="fleet-size-input"
            type="range"
            min={1}
            max={20}
            step={1}
            value={config.current_fleet_size}
            onChange={(e) => update("current_fleet_size", Number(e.target.value))}
            className="mt-1 w-full accent-blue-600"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="target-cpu-input">Target CPU Ceiling</label>
            <span className="tabular-nums text-blue-700 dark:text-blue-400">{config.target_utilization_pct}%</span>
          </div>
          <input
            id="target-cpu-input"
            type="range"
            min={35}
            max={95}
            step={5}
            value={config.target_utilization_pct}
            onChange={(e) => update("target_utilization_pct", Number(e.target.value))}
            className="mt-1 w-full accent-blue-600"
          />
        </div>

        <div>
          <span className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            On-Demand Floor Mode
          </span>
          <div className="mt-1 grid grid-cols-2 gap-1.5">
            {(
              [
                ["lower", "95% CI Lower"],
                ["point", "Point Forecast"],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => update("baseline_mode", val)}
                className={`rounded-md border px-2 py-1 text-xs font-semibold transition ${
                  config.baseline_mode === val
                    ? "border-blue-600 bg-blue-600 text-white"
                    : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label htmlFor="min-inst-input" className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              ASG Min
            </label>
            <input
              id="min-inst-input"
              type="number"
              min={1}
              max={50}
              value={config.min_instances}
              onChange={(e) => {
                const v = Math.max(1, Number(e.target.value));
                onChange({
                  ...config,
                  min_instances: v,
                  max_instances: config.max_instances !== null && config.max_instances < v ? v : config.max_instances,
                });
              }}
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1 text-sm tabular-nums dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>
          <div>
            <label htmlFor="max-inst-input" className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              ASG Max
            </label>
            <input
              id="max-inst-input"
              type="number"
              min={config.min_instances}
              max={100}
              value={config.max_instances ?? 12}
              onChange={(e) =>
                update("max_instances", Math.max(config.min_instances, Number(e.target.value)))
              }
              className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1 text-sm tabular-nums dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="max-spot-input">Max Spot Exposure</label>
            <span className="tabular-nums text-amber-700 dark:text-amber-400">
              {Math.round(config.max_spot_fraction * 100)}%
            </span>
          </div>
          <input
            id="max-spot-input"
            type="range"
            min={0}
            max={100}
            step={5}
            value={Math.round(config.max_spot_fraction * 100)}
            onChange={(e) => update("max_spot_fraction", Number(e.target.value) / 100)}
            className="mt-1 w-full accent-amber-600"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="min-discount-input">Min Spot Discount Cutoff</label>
            <span className="tabular-nums text-amber-700 dark:text-amber-400">
              {Math.round(config.min_spot_discount_pct * 100)}%
            </span>
          </div>
          <input
            id="min-discount-input"
            type="range"
            min={0}
            max={50}
            step={5}
            value={Math.round(config.min_spot_discount_pct * 100)}
            onChange={(e) => update("min_spot_discount_pct", Number(e.target.value) / 100)}
            className="mt-1 w-full accent-amber-600"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="hysteresis-input">Hysteresis Deadband</label>
            <span className="tabular-nums text-slate-700 dark:text-slate-300">
              {config.hysteresis_cpu_pct.toFixed(1)}%
            </span>
          </div>
          <input
            id="hysteresis-input"
            type="range"
            min={0}
            max={10}
            step={0.5}
            value={config.hysteresis_cpu_pct}
            onChange={(e) => update("hysteresis_cpu_pct", Number(e.target.value))}
            className="mt-1 w-full accent-blue-600"
          />
        </div>

        <div className="flex items-center justify-between pt-1">
          <label htmlFor="burst-headroom-toggle" className="text-xs font-semibold text-slate-700 dark:text-slate-300">
            Intra-Hour Burst Headroom
          </label>
          <input
            id="burst-headroom-toggle"
            type="checkbox"
            checked={config.burst_headroom_enabled}
            onChange={(e) => update("burst_headroom_enabled", e.target.checked)}
            className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
          />
        </div>
      </div>

      {/* Savings Plans & Multi-AZ Diversification */}
      <div className="mt-5 space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800">
        <h3 className="text-xs font-bold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          3. Savings Plan &amp; Multi-AZ Spot
        </h3>

        <div>
          <span className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
            Spot AZ Diversification
          </span>
          <div className="mt-1 grid grid-cols-2 gap-1.5">
            {(
              [
                [1, "Single Best AZ"],
                [2, "Split Across 2 AZs"],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => update("spot_az_count", val)}
                className={`rounded-md border px-2 py-1 text-xs font-semibold transition ${
                  config.spot_az_count === val
                    ? "border-teal-600 bg-teal-600 text-white"
                    : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-300">
            <label htmlFor="reserved-inst-input">Savings Plan Base (inst)</label>
            <span className="tabular-nums text-teal-700 dark:text-teal-400">
              {config.reserved_instances} inst ({Math.round(config.savings_plan_discount_pct * 100)}% off)
            </span>
          </div>
          <input
            id="reserved-inst-input"
            type="range"
            min={0}
            max={8}
            step={1}
            value={config.reserved_instances}
            onChange={(e) => update("reserved_instances", Number(e.target.value))}
            className="mt-1 w-full accent-teal-600"
          />
        </div>
      </div>
    </aside>
  );
}
