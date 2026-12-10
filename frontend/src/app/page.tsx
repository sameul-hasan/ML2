"use client";

import { useState } from "react";
import { Activity, BarChart3, ShieldCheck } from "lucide-react";
import TriageConsole from "@/components/TriageConsole";
import BenchmarksView from "@/components/BenchmarksView";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<"triage" | "benchmarks">("triage");

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Clinical Header */}
      <header className="border-b border-[var(--border-hairline)] bg-[var(--bg-card)]/90 backdrop-blur-sm sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-[var(--accent-teal)] text-white flex items-center justify-center shadow-sm">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-baseline gap-2.5">
                <h1 className="font-serif-display text-2xl sm:text-3xl tracking-tight text-[var(--ink-primary)]">
                  DermTriage
                </h1>
                <span className="font-mono-telemetry text-[11px] uppercase tracking-widest px-2 py-0.5 rounded-full bg-[var(--accent-teal-soft)] text-[var(--accent-teal)] font-medium">
                  HAM10000 · v0.1
                </span>
              </div>
              <p className="text-xs text-[var(--ink-secondary)]">
                Uncertainty-Aware &amp; Explainable Dermatoscopic Lesion Triage
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1.5 bg-[var(--bg-subtle)] p-1 rounded-xl border border-[var(--border-hairline)] self-start sm:self-auto">
            <button
              type="button"
              onClick={() => setActiveTab("triage")}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
                activeTab === "triage"
                  ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-sm"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <Activity className="w-4 h-4 text-[var(--accent-teal)]" />
              Clinical Triage Console
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("benchmarks")}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all cursor-pointer ${
                activeTab === "benchmarks"
                  ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-sm"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              }`}
            >
              <BarChart3 className="w-4 h-4 text-[var(--accent-teal)]" />
              Research Benchmarks
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {activeTab === "triage" ? <TriageConsole /> : <BenchmarksView />}
      </main>

      {/* Footer */}
      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-card)] py-4 px-6 text-xs text-[var(--ink-muted)]">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row justify-between gap-2">
          <span>DermTriage Research Prototype · Multimodal ConvNeXt-Tiny + MC Dropout + Grad-CAM++</span>
          <span className="font-mono-telemetry">For academic research &amp; decision-support demonstration only</span>
        </div>
      </footer>
    </div>
  );
}
