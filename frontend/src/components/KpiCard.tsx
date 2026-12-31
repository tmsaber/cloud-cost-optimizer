import type { ReactNode } from "react";

interface KpiCardProps {
  label: string;
  value: string;
  sublabel?: string;
  tone?: "neutral" | "teal" | "blue" | "amber" | "red";
  icon?: ReactNode;
}

const TONE_CLASSES: Record<NonNullable<KpiCardProps["tone"]>, string> = {
  neutral: "text-slate-600 dark:text-slate-300",
  teal: "text-teal-800 bg-teal-50 border-teal-200 dark:text-teal-300 dark:bg-teal-950/60 dark:border-teal-800",
  blue: "text-blue-800 bg-blue-50 border-blue-200 dark:text-blue-300 dark:bg-blue-950/60 dark:border-blue-800",
  amber: "text-amber-900 bg-amber-50 border-amber-200 dark:text-amber-300 dark:bg-amber-950/60 dark:border-amber-800",
  red: "text-red-800 bg-red-50 border-red-200 dark:text-red-300 dark:bg-red-950/60 dark:border-red-800",
};

export function KpiCard({ label, value, sublabel, tone = "neutral", icon }: KpiCardProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-colors dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
          {label}
        </span>
        {icon ? <span className="text-slate-500 dark:text-slate-400">{icon}</span> : null}
      </div>
      <div className="mt-2 flex items-baseline justify-between gap-2">
        <span className="text-2xl font-bold tabular-nums tracking-tight text-slate-900 dark:text-white">
          {value}
        </span>
      </div>
      {sublabel ? (
        <div className="mt-2">
          {tone === "neutral" ? (
            <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
              {sublabel}
            </span>
          ) : (
            <span
              className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-semibold ${TONE_CLASSES[tone]}`}
            >
              {sublabel}
            </span>
          )}
        </div>
      ) : null}
    </div>
  );
}
