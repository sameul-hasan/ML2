"use client";

import { useEffect, useState } from "react";
import { BarChart3, RefreshCw, Terminal } from "lucide-react";
import type { EvalRunMetrics } from "@/lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export default function BenchmarksView() {
  const [runs, setRuns] = useState<EvalRunMetrics[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  const loadMetrics = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/metrics`);
      if (res.ok) {
        const data: EvalRunMetrics[] = await res.json();
        setRuns(data);
      }
    } catch {
      // Backend offline
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadMetrics();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-serif-display text-3xl text-[var(--ink-primary)]">
            Model Evaluation &amp; Calibration Benchmarks
          </h2>
          <p className="text-sm text-[var(--ink-secondary)]">
            Leakage-free HAM10000 test split metrics with 1,000-sample bootstrapped 95% confidence
            intervals
          </p>
        </div>

        <button
          type="button"
          onClick={loadMetrics}
          className="flex items-center gap-2 px-3.5 py-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] text-xs font-medium hover:bg-[var(--bg-subtle)] cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Metrics
        </button>
      </div>

      {runs.length === 0 ? (
        <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl p-8 space-y-4">
          <div className="flex items-center gap-3">
            <BarChart3 className="w-6 h-6 text-[var(--accent-teal)]" />
            <h3 className="font-serif-display text-2xl text-[var(--ink-primary)]">
              No Evaluation Runs Found Yet
            </h3>
          </div>
          <p className="text-sm text-[var(--ink-secondary)]">
            Once training and evaluation complete, summaries saved in{" "}
            <code className="font-mono-telemetry">artifacts/eval/*/metrics.json</code> will appear
            automatically in this comparison table.
          </p>
          <div className="bg-[var(--bg-subtle)] rounded-xl p-4 font-mono-telemetry text-xs text-[var(--ink-primary)] space-y-1.5">
            <div className="flex items-center gap-2 text-[var(--ink-muted)] mb-1">
              <Terminal className="w-3.5 h-3.5" />
              <span>Run training &amp; evaluation:</span>
            </div>
            <div>.venv/bin/python -m ml.train --model derm_triage_net --loss cb_focal --epochs 20</div>
            <div>
              .venv/bin/python -m ml.evaluate --model derm_triage_net --checkpoint
              artifacts/checkpoints/derm_triage_net_cb_focal_best.pt
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 text-xs uppercase tracking-wider text-[var(--ink-secondary)]">
                <th className="py-3.5 px-4">Model</th>
                <th className="py-3.5 px-4">Accuracy</th>
                <th className="py-3.5 px-4">Balanced Acc</th>
                <th className="py-3.5 px-4">Macro-F1 (95% CI)</th>
                <th className="py-3.5 px-4">Macro-AUROC</th>
                <th className="py-3.5 px-4">High-Risk Sens.</th>
                <th className="py-3.5 px-4">ECE ↓</th>
                <th className="py-3.5 px-4">Brier ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)] font-mono-telemetry text-xs">
              {runs.map((r) => (
                <tr key={r.checkpoint} className="hover:bg-[var(--bg-canvas)]/50">
                  <td className="py-3.5 px-4 font-sans font-semibold text-sm text-[var(--ink-primary)]">
                    {r.model}
                  </td>
                  <td className="py-3.5 px-4">{(r.metrics.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-3.5 px-4">{(r.metrics.balanced_accuracy * 100).toFixed(2)}%</td>
                  <td className="py-3.5 px-4 text-[var(--accent-teal)] font-semibold">
                    {(r.metrics.macro_f1 * 100).toFixed(2)}%{" "}
                    <span className="text-[var(--ink-muted)] font-normal">
                      [{(r.bootstrap_ci95.macro_f1_ci95[0] * 100).toFixed(1)},{" "}
                      {(r.bootstrap_ci95.macro_f1_ci95[1] * 100).toFixed(1)}]
                    </span>
                  </td>
                  <td className="py-3.5 px-4">{r.metrics.macro_auroc.toFixed(4)}</td>
                  <td className="py-3.5 px-4">
                    {(r.metrics.high_risk_sensitivity * 100).toFixed(2)}%
                  </td>
                  <td className="py-3.5 px-4">{r.metrics.ece.toFixed(4)}</td>
                  <td className="py-3.5 px-4">{r.metrics.brier_score.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
