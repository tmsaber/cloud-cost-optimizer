import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Boxes,
  Cpu,
  Database,
  History,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  ShieldCheck,
  Sun,
} from "lucide-react";
import { api } from "./api";
import { BacktestTab } from "./components/BacktestTab";
import { GovernanceTab } from "./components/GovernanceTab";
import { MlopsTab } from "./components/MlopsTab";
import { OverviewTab } from "./components/OverviewTab";
import { SidebarControls } from "./components/SidebarControls";
import { SpotRiskTab } from "./components/SpotRiskTab";
import { TrackingTab } from "./components/TrackingTab";

const Twin3DTab = lazy(() => import("./components/Twin3DTab"));
import type {
  BacktestResponse,
  CompareStrategiesResponse,
  GovernanceResponse,
  MlopsResponse,
  OptimizeRequest,
  OptimizeResponse,
  OptionsResponse,
  TrackingResponse,
} from "./types";

type TabId = "overview" | "spot" | "twin3d" | "backtest" | "tracking" | "mlops" | "governance";

const DEFAULT_CONFIG: OptimizeRequest = {
  workload: "mock",
  region: "us-east-1",
  instance_type: "c5.xlarge",
  manual_on_demand_price: null,
  current_fleet_size: 4,
  target_utilization_pct: 70,
  baseline_mode: "lower",
  min_instances: 1,
  max_instances: 12,
  reserved_instances: 0,
  savings_plan_discount_pct: 0.3,
  max_spot_fraction: 0.65,
  min_spot_discount_pct: 0.05,
  hysteresis_cpu_pct: 3.0,
  burst_headroom_enabled: true,
  spot_risk_weight: 0.5,
  spot_az_count: 1,
};

const TABS: Array<{ id: TabId; label: string; icon: typeof Cpu }> = [
  { id: "overview", label: "Forecast & Schedule", icon: BarChart3 },
  { id: "spot", label: "Spot Placement & Risk", icon: Cpu },
  { id: "twin3d", label: "3D Cluster Twin", icon: Boxes },
  { id: "backtest", label: "Rolling Backtest", icon: History },
  { id: "tracking", label: "Model Tracking", icon: Activity },
  { id: "mlops", label: "MLOps Lifecycle", icon: ShieldCheck },
  { id: "governance", label: "Contract & Provenance", icon: Database },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [darkMode, setDarkMode] = useState(false);

  const [config, setConfig] = useState<OptimizeRequest>(DEFAULT_CONFIG);
  const [options, setOptions] = useState<OptionsResponse | null>(null);
  const [optData, setOptData] = useState<OptimizeResponse | null>(null);
  const [comparisonData, setComparisonData] = useState<CompareStrategiesResponse | null>(null);
  const [backtestData, setBacktestData] = useState<BacktestResponse | null>(null);
  const [backtestWindowDays, setBacktestWindowDays] = useState<number>(14);
  const [loadingBacktest, setLoadingBacktest] = useState(false);
  const [trackingData, setTrackingData] = useState<TrackingResponse | null>(null);
  const [mlopsData, setMlopsData] = useState<MlopsResponse | null>(null);
  const [govData, setGovData] = useState<GovernanceResponse | null>(null);

  const [loadingOpt, setLoadingOpt] = useState(true);
  const [refreshingData, setRefreshingData] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const secondaryLoadedRef = useRef(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const loadSecondary = useCallback(async () => {
    const opts = await api.getOptions();
    setOptions(opts);
    const trk = await api.getTracking();
    setTrackingData(trk);
    const gov = await api.getGovernance();
    setGovData(gov);
    const ml = await api.getMlops();
    setMlopsData(ml);
    secondaryLoadedRef.current = true;
  }, []);

  useEffect(() => {
    api
      .getOptions()
      .then((opts) => setOptions(opts))
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : "Failed to load platform options");
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setLoadingOpt(true);
      api
        .optimize(config, controller.signal)
        .then(async (optRes) => {
          setOptData(optRes);
          setErrorMsg(null);
          const cmpRes = await api.compareStrategies(config, controller.signal);
          setComparisonData(cmpRes);
          if (!secondaryLoadedRef.current) {
            await loadSecondary();
          }
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setErrorMsg(err instanceof Error ? err.message : "Optimization failed");
        })
        .finally(() => setLoadingOpt(false));
    }, 140);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [config, loadSecondary]);

  useEffect(() => {
    if (activeTab !== "backtest") return;
    const controller = new AbortController();
    setLoadingBacktest(true);
    api
      .backtest({ ...config, window_days: backtestWindowDays }, controller.signal)
      .then((res) => {
        setBacktestData(res);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setErrorMsg(err instanceof Error ? err.message : "Rolling backtest failed");
      })
      .finally(() => setLoadingBacktest(false));

    return () => controller.abort();
  }, [activeTab, config, backtestWindowDays]);

  const handleRefreshMock = async () => {
    setRefreshingData(true);
    setErrorMsg(null);
    try {
      await api.refreshMockData(30);
      const [opt, cmp] = await Promise.all([
        api.optimize(config),
        api.compareStrategies(config),
        loadSecondary(),
      ]);
      setOptData(opt);
      setComparisonData(cmp);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to refresh simulation data");
    } finally {
      setRefreshingData(false);
    }
  };

  const summary = optData?.summary;
  const freshness = optData?.freshness;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Top Bar */}
      <header className="relative z-20 border-b border-slate-200 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              aria-label={sidebarOpen ? "Collapse simulator sidebar" : "Expand simulator sidebar"}
              className="inline-flex items-center justify-center rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {sidebarOpen ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeftOpen className="h-4 w-4" />}
            </button>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white sm:text-xl">
                Dynamic Energy &amp; Cloud Cost Optimizer
              </h1>
              <p className="text-xs text-slate-600 dark:text-slate-400">
                {freshness?.last_timestamp ? `Data as of ${freshness.last_timestamp}` : "Connecting telemetry..."}
                {summary ? ` · Champion ${summary.champion_version} · Spot ${summary.spot_forecast_method}` : ""}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-950 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-200">
              <AlertTriangle className="h-3.5 w-3.5" />
              {summary?.replay_mode ? "Real NAB AWS Replay + Sim Spot" : "Simulated Mode · No Live AWS"}
            </span>

            {freshness ? (
              <span
                className={`inline-flex items-center rounded-full border px-2.5 py-1 text-xs font-semibold ${
                  freshness.replay_mode
                    ? "border-blue-200 bg-blue-50 text-blue-800 dark:border-blue-800 dark:bg-blue-950/50 dark:text-blue-300"
                    : freshness.is_fresh
                    ? "border-teal-200 bg-teal-50 text-teal-800 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300"
                    : "border-red-200 bg-red-50 text-red-800 dark:border-red-800 dark:bg-red-950/50 dark:text-red-300"
                }`}
              >
                {freshness.replay_mode
                  ? "Historical AWS Replay"
                  : freshness.is_fresh
                  ? `Fresh (${freshness.age_hours ?? 0}h)`
                  : `Stale (${freshness.age_hours ?? "?"}h)`}
              </span>
            ) : null}

            <button
              type="button"
              onClick={handleRefreshMock}
              disabled={refreshingData}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshingData ? "animate-spin" : ""}`} />
              {refreshingData ? "Refreshing..." : "Refresh Mock Data"}
            </button>

            <button
              type="button"
              onClick={() => setDarkMode((v) => !v)}
              aria-label={darkMode ? "Switch to light mode" : "Switch to dark mode"}
              className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-white p-1.5 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="mx-auto flex max-w-[1600px] flex-col lg:flex-row">
        <SidebarControls
          options={options}
          config={config}
          onChange={setConfig}
          onReset={() => setConfig(DEFAULT_CONFIG)}
          open={sidebarOpen}
        />

        <main className="min-w-0 flex-1 p-4 sm:p-6">
          {/* Stale warning or API error callout */}
          {errorMsg ? (
            <div role="alert" className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-200">
              {errorMsg}
            </div>
          ) : null}

          {freshness && !freshness.is_fresh ? (
            <div role="alert" className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs font-semibold text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-200">
              <span>Stale data warning: {freshness.message}</span>
              <button
                type="button"
                onClick={handleRefreshMock}
                className="rounded-md bg-red-700 px-2.5 py-1 text-white hover:bg-red-800"
              >
                Refresh Simulation Now
              </button>
            </div>
          ) : null}

          {/* Tab Navigation */}
          <nav aria-label="Dashboard sections" className="mb-6 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2 dark:border-slate-800">
            <div role="tablist" aria-label="Dashboard views" className="flex flex-wrap gap-1.5">
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const selected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => setActiveTab(tab.id)}
                    className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
                      selected
                        ? "bg-blue-600 text-white shadow-sm"
                        : "text-slate-700 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-slate-800"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {tab.label}
                  </button>
                );
              })}
            </div>
            {loadingOpt ? (
              <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                Updating forecast...
              </span>
            ) : null}
          </nav>

          {/* Active View */}
          {activeTab === "overview" && optData ? (
            <OverviewTab
              data={optData}
              comparison={comparisonData}
              config={config}
              onPatchConfig={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
            />
          ) : null}
          {activeTab === "spot" && optData ? <SpotRiskTab data={optData} /> : null}
          {activeTab === "twin3d" && optData ? (
            <Suspense
              fallback={
                <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
                  Loading Blender 3D Infrastructure Twin...
                </div>
              }
            >
              <Twin3DTab
                data={optData}
                config={config}
                onPatchConfig={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
              />
            </Suspense>
          ) : null}
          {activeTab === "backtest" ? (
            <BacktestTab
              data={backtestData}
              loading={loadingBacktest}
              windowDays={backtestWindowDays}
              onChangeWindowDays={setBacktestWindowDays}
            />
          ) : null}
          {activeTab === "tracking" ? <TrackingTab data={trackingData} /> : null}
          {activeTab === "mlops" ? (
            <MlopsTab
              data={mlopsData}
              onRefresh={async () => {
                const [ml, opt] = await Promise.all([api.getMlops(), api.optimize(config)]);
                setMlopsData(ml);
                setOptData(opt);
              }}
            />
          ) : null}
          {activeTab === "governance" ? <GovernanceTab data={govData} /> : null}

          {!optData && !errorMsg ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
              Running SARIMAX &amp; Spot quantile simulation...
            </div>
          ) : null}

          <footer className="mt-8 border-t border-slate-200 pt-4 text-xs text-slate-600 dark:border-slate-800 dark:text-slate-400">
            <strong>Transparency note:</strong> All AWS utilization, Spot pricing, and On-Demand catalog quotes shown here run in local simulation mode (no paid AWS account required).
          </footer>
        </main>
      </div>
    </div>
  );
}
