import type {
  BacktestResponse,
  CompareStrategiesResponse,
  GovernanceResponse,
  MlopsResponse,
  OptimizeRequest,
  OptimizeResponse,
  OptimizeSurfaceResponse,
  OptionsResponse,
  TrackingResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOptions: () => requestJson<OptionsResponse>("/api/options"),
  optimize: (payload: OptimizeRequest, signal?: AbortSignal) =>
    requestJson<OptimizeResponse>("/api/optimize", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  compareStrategies: (payload: OptimizeRequest, signal?: AbortSignal) =>
    requestJson<CompareStrategiesResponse>("/api/compare-strategies", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  optimizeSurface: (payload: OptimizeRequest, signal?: AbortSignal) =>
    requestJson<OptimizeSurfaceResponse>("/api/optimize-surface", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  backtest: (
    payload: OptimizeRequest & { window_days: number },
    signal?: AbortSignal
  ) =>
    requestJson<BacktestResponse>("/api/backtest", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  getTracking: () => requestJson<TrackingResponse>("/api/tracking"),
  getMlops: () => requestJson<MlopsResponse>("/api/mlops"),
  retrain: (nFolds = 3, sarimaxMaxiter = 80) =>
    requestJson<{
      status: string;
      champion_before: string;
      champion_after: string;
      promoted_version: string | null;
      error: string | null;
      evaluations: Array<{
        model_type: string;
        cv_mae: number;
        test_mae: number;
        passed_gates: boolean;
        rejection_reasons: string[];
      }>;
    }>("/api/mlops/retrain", {
      method: "POST",
      body: JSON.stringify({
        n_folds: nFolds,
        sarimax_maxiter: sarimaxMaxiter,
        reason: "web_ui_retrain",
      }),
    }),
  rollback: (versionId?: string) =>
    requestJson<{ restored_version: string; model_type: string; status: string }>(
      "/api/mlops/rollback",
      {
        method: "POST",
        body: JSON.stringify({
          version_id: versionId ?? null,
          reason: "Web UI operator rollback",
        }),
      }
    ),
  getGovernance: () => requestJson<GovernanceResponse>("/api/governance"),
  refreshMockData: (lookbackDays = 30) =>
    requestJson<{
      rows: number;
      last_timestamp: string;
      is_fresh: boolean;
      age_hours: number;
    }>("/api/ingest/mock", {
      method: "POST",
      body: JSON.stringify({ lookback_days: lookbackDays }),
    }),
};
