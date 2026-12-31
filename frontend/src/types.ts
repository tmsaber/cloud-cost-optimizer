export type BaselineMode = "lower" | "point";

export interface OptimizeRequest {
  workload: string;
  region: string;
  instance_type: string;
  manual_on_demand_price: number | null;
  current_fleet_size: number;
  target_utilization_pct: number;
  baseline_mode: BaselineMode;
  min_instances: number;
  max_instances: number | null;
  reserved_instances: number;
  savings_plan_discount_pct: number;
  max_spot_fraction: number;
  min_spot_discount_pct: number;
  hysteresis_cpu_pct: number;
  burst_headroom_enabled: boolean;
  spot_risk_weight: number;
  spot_az_count: number;
}

export interface WorkloadOption {
  id: string;
  label: string;
  kind: string;
  description: string;
  cached: boolean;
}

export interface OptionsResponse {
  regions: string[];
  instance_types: string[];
  on_demand_catalog: Record<string, Record<string, number>>;
  workloads: WorkloadOption[];
}

export interface FreshnessInfo {
  is_fresh: boolean;
  age_hours: number | null;
  last_timestamp: string | null;
  message: string;
  replay_mode?: boolean;
}

export interface OptimizeSummary {
  horizon_hours: number;
  naive_all_on_demand_cost: number;
  optimized_cost: number;
  total_reserved_cost?: number;
  total_savings: number;
  savings_pct: number;
  avg_on_demand_instances: number;
  avg_reserved_instances?: number;
  avg_spot_instances: number;
  spot_exposure_pct: number;
  p95_spike_total_cost: number;
  interruption_fallback_total_cost: number;
  risk_adjusted_savings: number;
  economic_cutoff_hours: number;
  selected_instance_type: string;
  selected_availability_zone: string;
  cpu_source: string;
  spot_source: string;
  on_demand_source: string;
  is_simulated: boolean;
  spot_forecast_method: string;
  burst_headroom_pct: number;
  champion_version: string;
  champion_model_type: string;
  workload?: string;
  replay_mode?: boolean;
  cutoff_price_threshold: number;
  model_spec_label: string;
  spot_cv_mae_model: number | null;
  spot_cv_mae_baseline: number | null;
  spot_cv_p95_coverage: number | null;
}

export interface ObservedPoint {
  timestamp: string;
  cpu_avg: number;
  cpu_max: number;
  spot_price_avg: number;
}

export interface SchedulePoint {
  timestamp: string;
  cpu_forecast: number;
  cpu_lower: number;
  cpu_upper: number;
  cpu_with_burst: number;
  on_demand_count: number;
  reserved_covered_count?: number;
  on_demand_flex_count?: number;
  spot_count: number;
  total_instances: number;
  instance_type: string;
  availability_zone: string;
  spot_price_assumed: number;
  spot_price_p95: number;
  spot_price_risk_adjusted: number;
  on_demand_price_per_hour: number;
  reserved_cost?: number;
  on_demand_cost: number;
  spot_cost: number;
  optimized_total_cost: number;
  p95_spike_total_cost: number;
  naive_all_on_demand_cost: number;
  savings: number;
  allocation_mode: string;
  spot_forecast_method: string;
}

export interface SpotCandidate {
  instance_type: string;
  availability_zone: string;
  spot_median: number;
  spot_p95: number;
  spot_max: number;
  spike_rate_pct: number;
  risk_adjusted_spot_price: number;
  on_demand_price: number;
  expected_discount_pct: number;
  spot_source: string;
  on_demand_source: string;
}

export interface SpotAzAllocation {
  instance_type: string;
  availability_zone: string;
  weight: number;
  share_pct: number;
  spot_median: number;
  spot_p95: number;
  risk_adjusted_spot_price: number;
}

export interface OptimizeResponse {
  summary: OptimizeSummary;
  freshness: FreshnessInfo;
  observed_tail: ObservedPoint[];
  schedule: SchedulePoint[];
  spot_ranking: SpotCandidate[];
  spot_az_allocations?: SpotAzAllocation[];
}

export interface BacktestDayRow {
  day_index: number;
  date: string;
  hours: number;
  all_on_demand_cost: number;
  planned_optimized_cost: number;
  realized_optimized_cost: number;
  p95_spike_cost: number;
  realized_savings: number;
  realized_savings_pct: number;
  avg_instances: number;
  spot_exposure_pct: number;
  cutoff_hours: number;
  sla_breach_hours: number;
  saturation_hours: number;
  cpu_mae: number;
}

export interface BacktestResponse {
  workload: string;
  instance_type: string;
  availability_zone: string;
  window_days: number;
  summary: {
    days_evaluated: number;
    total_hours: number;
    total_all_on_demand_cost: number;
    total_planned_cost: number;
    total_realized_cost: number;
    total_realized_savings: number;
    realized_savings_pct: number;
    total_p95_risk_cost: number;
    total_cutoff_hours: number;
    total_sla_breach_hours: number;
    total_saturation_hours: number;
    avg_daily_mae: number;
  };
  days: BacktestDayRow[];
}

export interface StrategyComparisonRow {
  name: string;
  description: string;
  baseline_mode: BaselineMode;
  target_utilization_pct: number;
  max_spot_pct: number;
  naive_cost: number;
  optimized_cost: number;
  total_savings: number;
  savings_pct: number;
  p95_spike_total_cost: number;
  risk_adjusted_savings: number;
  spot_exposure_pct: number;
  avg_on_demand_instances: number;
  avg_spot_instances: number;
  economic_cutoff_hours: number;
}

export interface CompareStrategiesResponse {
  workload: string;
  selected_instance_type: string;
  selected_availability_zone: string;
  strategies: StrategyComparisonRow[];
}

export interface TrackingRun {
  forecast_file: string;
  total_hours: number;
  backfilled_hours: number;
  mae: number | null;
  bias: number | null;
  mape_pct: number | null;
}

export interface TrackingPoint {
  timestamp: string;
  actual: number;
  predicted: number;
  residual: number;
  abs_error: number;
  source_file: string;
}

export interface TrackingResponse {
  runs: TrackingRun[];
  points: TrackingPoint[];
  summary: {
    total_runs: number;
    evaluated_hours: number;
    rolling_mae: number | null;
    rolling_bias: number | null;
    rolling_mape: number | null;
  };
}

export interface RegistryVersion {
  version_id: string;
  model_type: string;
  status: string;
  artifact_sha256: string;
  created_at: string;
  mlflow_run_id: string | null;
  cv_mae: number | null;
  cv_rmse: number | null;
  test_mae: number | null;
  test_rmse: number | null;
  notes: string;
}

export interface LifecycleEvent {
  timestamp: string;
  action: string;
  version_id: string;
  previous_champion: string | null;
  reason: string;
}

export interface SeriesDriftMetrics {
  column: string;
  reference_count: number;
  recent_count: number;
  reference_mean: number;
  recent_mean: number;
  ks_stat: number;
  ks_pvalue: number;
  psi: number;
  ks_drift: boolean;
  psi_level: "stable" | "warning" | "drift";
}

export interface DriftReport {
  status: "healthy" | "warning" | "drift_detected" | "insufficient_data";
  drift_detected: boolean;
  trigger_reasons: string[];
  warnings: string[];
  cpu_drift: SeriesDriftMetrics | null;
  spot_drift: SeriesDriftMetrics | null;
  evaluated_rows: number;
  rolling_mae: number | null;
  rolling_bias: number | null;
  rolling_mape: number | null;
  checked_at: string;
}

export interface MlflowRunRow {
  run_id: string;
  run_name: string;
  model_type: string | null;
  role: string | null;
  cv_mae: number | null;
  test_mae: number | null;
  naive_cv_mae: number | null;
  status: string;
}

export interface MlopsResponse {
  active_champion_version: string;
  versions: RegistryVersion[];
  history: LifecycleEvent[];
  drift: DriftReport | null;
  mlflow_runs: MlflowRunRow[];
}

export interface GovernanceResponse {
  passed: boolean;
  errors: string[];
  observations: number;
  known_columns: number;
  guarded_columns: number;
  provenance: Array<{ component: string; source: string; simulated: boolean }>;
  schema: Array<{
    column: string;
    dtype: string;
    forecast_availability: string;
    min: number | null;
    max: number | null;
    notes: string;
  }>;
}

export interface SurfacePoint {
  max_spot_fraction: number;
  spot_cap_pct: number;
  target_utilization_pct: number;
  optimized_cost: number;
  total_savings: number;
  savings_pct: number;
  risk_adjusted_savings: number;
  p95_spike_total_cost: number;
  spot_exposure_pct: number;
  avg_instances: number;
  economic_cutoff_hours: number;
  is_pareto: boolean;
}

export interface OptimizeSurfaceResponse {
  workload: string;
  selected_instance_type: string;
  selected_availability_zone: string;
  spot_fractions_pct: number[];
  target_utils_pct: number[];
  recommended_point: SurfacePoint;
  points: SurfacePoint[];
}
