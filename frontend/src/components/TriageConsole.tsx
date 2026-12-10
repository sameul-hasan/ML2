"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Info,
  Layers,
  Loader2,
  Sliders,
  Stethoscope,
  Upload,
} from "lucide-react";
import type { ModelStatus, TriageResponse } from "@/lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const LOCALIZATIONS = [
  "abdomen",
  "acral",
  "back",
  "chest",
  "ear",
  "face",
  "foot",
  "genital",
  "hand",
  "lower extremity",
  "neck",
  "scalp",
  "trunk",
  "upper extremity",
  "unknown",
];

const FALLBACK_MODELS: ModelStatus[] = [
  {
    name: "derm_triage_net",
    display_name: "DermTriageNet (Proposed)",
    architecture: "ConvNeXt-Tiny + Metadata Gated Fusion",
    has_checkpoint: false,
    checkpoint_path: null,
  },
  {
    name: "swin_tiny",
    display_name: "Swin-Tiny",
    architecture: "Hierarchical Vision Transformer",
    has_checkpoint: false,
    checkpoint_path: null,
  },
  {
    name: "densenet121",
    display_name: "DenseNet-121",
    architecture: "Transfer-Learned Dense CNN",
    has_checkpoint: false,
    checkpoint_path: null,
  },
  {
    name: "custom_cnn",
    display_name: "Custom Residual CNN",
    architecture: "5-Block Residual CNN (From Scratch)",
    has_checkpoint: false,
    checkpoint_path: null,
  },
];

export default function TriageConsole() {
  const [models, setModels] = useState<ModelStatus[]>(FALLBACK_MODELS);
  const [selectedModel, setSelectedModel] = useState<string>("derm_triage_net");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [age, setAge] = useState<string>("");
  const [sex, setSex] = useState<string>("");
  const [localization, setLocalization] = useState<string>("");
  const [mcSamples, setMcSamples] = useState<number>(10);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TriageResponse | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(75);
  const [sideBySide, setSideBySide] = useState<boolean>(false);

  useEffect(() => {
    fetch(`${API_URL}/models`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ModelStatus[] | null) => {
        if (data && data.length > 0) setModels(data);
      })
      .catch(() => {
        // Backend may not be running yet during static preview
      });
  }, []);

  const handleFileSelect = (selected: File | null) => {
    if (!selected) return;
    setFile(selected);
    setError(null);
    const url = URL.createObjectURL(selected);
    setPreviewUrl(url);
  };

  const handleDrop = (e: React.DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) handleFileSelect(dropped);
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please upload a dermatoscopic lesion image first.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model_name", selectedModel);
      formData.append("mc_samples", String(mcSamples));
      if (age.trim() !== "") formData.append("age", age.trim());
      if (sex !== "") formData.append("sex", sex);
      if (localization !== "") formData.append("localization", localization);

      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || `Server returned ${res.status}`);
      }

      const data: TriageResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message}. Ensure FastAPI is running on ${API_URL}.`
          : "Prediction request failed."
      );
    } finally {
      setLoading(false);
    }
  };

  const getBannerStyle = (action: string) => {
    if (action === "HIGH_RISK_PRIORITY") {
      return {
        bg: "bg-[var(--risk-high-soft)] border-[var(--risk-high)]/30",
        text: "text-[var(--risk-high)]",
        label: "High-Risk Priority Referral",
        icon: <AlertTriangle className="w-5 h-5 text-[var(--risk-high)] shrink-0" />,
      };
    }
    if (action === "REFER_TO_SPECIALIST") {
      return {
        bg: "bg-[var(--risk-refer-soft)] border-[var(--risk-refer)]/30",
        text: "text-[var(--risk-refer)]",
        label: "Uncertain — Refer to Specialist",
        icon: <Stethoscope className="w-5 h-5 text-[var(--risk-refer)] shrink-0" />,
      };
    }
    return {
      bg: "bg-[var(--risk-low-soft)] border-[var(--risk-low)]/30",
      text: "text-[var(--risk-low)]",
      label: "Low-Risk Auto-Triage",
      icon: <CheckCircle2 className="w-5 h-5 text-[var(--risk-low)] shrink-0" />,
    };
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
      {/* Left Column: Intake & Model Controls */}
      <form
        onSubmit={handleAnalyze}
        className="lg:col-span-5 bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl p-6 shadow-xs space-y-6"
      >
        <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-4">
          <div>
            <h2 className="font-serif-display text-2xl text-[var(--ink-primary)]">
              Lesion Intake
            </h2>
            <p className="text-xs text-[var(--ink-secondary)]">
              Upload a dermatoscopic image and optional clinical metadata
            </p>
          </div>
          <span className="font-mono-telemetry text-[11px] px-2.5 py-1 rounded-md bg-[var(--bg-subtle)] text-[var(--ink-secondary)]">
            224×224 RGB
          </span>
        </div>

        {/* Dropzone */}
        <label
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDrop}
          className="block border-2 border-dashed border-[var(--border-hairline)] hover:border-[var(--accent-teal)] rounded-xl p-5 text-center cursor-pointer transition-colors bg-[var(--bg-canvas)]/60"
        >
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
          />
          {previewUrl ? (
            <div className="space-y-3">
              <img
                src={previewUrl}
                alt="Lesion preview"
                className="w-44 h-44 object-cover rounded-xl mx-auto border border-[var(--border-hairline)] shadow-xs"
              />
              <p className="text-xs text-[var(--ink-secondary)] font-mono-telemetry truncate">
                {file?.name} · Click or drop to replace
              </p>
            </div>
          ) : (
            <div className="py-6 space-y-2">
              <Upload className="w-8 h-8 text-[var(--accent-teal)] mx-auto" />
              <p className="text-sm font-medium text-[var(--ink-primary)]">
                Drop dermatoscopic image or browse
              </p>
              <p className="text-xs text-[var(--ink-muted)]">
                Supports PNG, JPG, WEBP from HAM10000 or clinic dermoscope
              </p>
            </div>
          )}
        </label>

        {/* Model Selector */}
        <div className="space-y-2">
          <label className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-secondary)] flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-[var(--accent-teal)]" />
            Architecture
          </label>
          <select
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-[var(--accent-teal)]/30"
          >
            {models.map((m) => (
              <option key={m.name} value={m.name}>
                {m.display_name} — {m.has_checkpoint ? "Trained Checkpoint" : "Demo Architecture"}
              </option>
            ))}
          </select>
        </div>

        {/* Clinical Metadata */}
        <div className="space-y-3 pt-2 border-t border-[var(--border-hairline)]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
              Clinical Metadata (Optional)
            </span>
            <span className="text-[11px] text-[var(--ink-muted)]">
              Used by DermTriageNet Gated Fusion
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[var(--ink-secondary)] mb-1">Age (yrs)</label>
              <input
                type="number"
                min={0}
                max={110}
                placeholder="e.g. 52"
                value={age}
                onChange={(e) => setAge(e.target.value)}
                className="w-full rounded-xl border border-[var(--border-hairline)] px-3 py-2 text-sm bg-[var(--bg-card)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-teal)]/30"
              />
            </div>

            <div>
              <label className="block text-xs text-[var(--ink-secondary)] mb-1">Sex</label>
              <select
                value={sex}
                onChange={(e) => setSex(e.target.value)}
                className="w-full rounded-xl border border-[var(--border-hairline)] px-3 py-2 text-sm bg-[var(--bg-card)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-teal)]/30"
              >
                <option value="">Unspecified</option>
                <option value="female">Female</option>
                <option value="male">Male</option>
                <option value="unknown">Unknown</option>
              </select>
            </div>
          </div>

          <div>
            <label className="block text-xs text-[var(--ink-secondary)] mb-1">
              Anatomical Localization
            </label>
            <select
              value={localization}
              onChange={(e) => setLocalization(e.target.value)}
              className="w-full rounded-xl border border-[var(--border-hairline)] px-3 py-2 text-sm bg-[var(--bg-card)] focus:outline-none focus:ring-2 focus:ring-[var(--accent-teal)]/30"
            >
              <option value="">Unspecified</option>
              {LOCALIZATIONS.map((loc) => (
                <option key={loc} value={loc}>
                  {loc.charAt(0).toUpperCase() + loc.slice(1)}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* MC Dropout Samples */}
        <div className="space-y-2 pt-2 border-t border-[var(--border-hairline)]">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold uppercase tracking-wider text-[var(--ink-secondary)] flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5 text-[var(--accent-teal)]" />
              MC Dropout Passes
            </span>
            <span className="font-mono-telemetry font-semibold text-[var(--accent-teal)]">
              T = {mcSamples}
            </span>
          </div>
          <input
            type="range"
            min={3}
            max={25}
            value={mcSamples}
            onChange={(e) => setMcSamples(Number(e.target.value))}
            className="w-full accent-[var(--accent-teal)]"
          />
        </div>

        {error && (
          <div className="p-3 rounded-xl bg-[var(--risk-high-soft)] border border-[var(--risk-high)]/30 text-xs text-[var(--risk-high)]">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full py-3 px-4 rounded-xl bg-[var(--accent-teal)] hover:bg-[#095555] text-white font-semibold text-sm transition-colors flex items-center justify-center gap-2 disabled:opacity-60 cursor-pointer"
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              Running MC Dropout &amp; Grad-CAM++...
            </>
          ) : (
            "Run Triage Analysis"
          )}
        </button>
      </form>

      {/* Right Column: Diagnostic & Explainability Panel */}
      <div className="lg:col-span-7 space-y-6">
        {!result ? (
          <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl p-10 text-center space-y-3">
            <Eye className="w-10 h-10 text-[var(--accent-teal)]/60 mx-auto" />
            <h3 className="font-serif-display text-2xl text-[var(--ink-primary)]">
              Awaiting Dermatoscopic Scan
            </h3>
            <p className="text-sm text-[var(--ink-secondary)] max-w-md mx-auto">
              Upload a skin lesion image and click <strong>Run Triage Analysis</strong> to inspect
              calibrated 7-class probabilities, Monte Carlo Dropout uncertainty, and Grad-CAM++
              lesion localization.
            </p>
          </div>
        ) : (
          <>
            {/* Demo Weights Notice */}
            {result.is_demo_weights && (
              <div className="flex items-start gap-2.5 p-3.5 rounded-xl bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-xs text-[var(--ink-secondary)]">
                <Info className="w-4 h-4 text-[var(--accent-teal)] shrink-0 mt-0.5" />
                <span>
                  <strong>Architecture Preview Mode:</strong> No trained checkpoint found for{" "}
                  <code className="font-mono-telemetry">{result.model_used}</code> in{" "}
                  <code className="font-mono-telemetry">artifacts/checkpoints/</code>. Running with
                  untrained weights to demonstrate the full MC Dropout + Grad-CAM++ pipeline.
                </span>
              </div>
            )}

            {/* Triage Decision Banner */}
            {(() => {
              const banner = getBannerStyle(result.triage_action);
              return (
                <div className={`rounded-2xl border p-5 flex items-start gap-3.5 ${banner.bg}`}>
                  {banner.icon}
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`text-sm font-bold uppercase tracking-wide ${banner.text}`}>
                        {banner.label}
                      </span>
                      <span className="font-mono-telemetry text-xs px-2 py-0.5 rounded-md bg-white/70 text-[var(--ink-primary)]">
                        {result.predicted_class.toUpperCase()} · {result.predicted_name}
                      </span>
                    </div>
                    <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                      {result.triage_reason}
                    </p>
                  </div>
                </div>
              );
            })()}

            {/* Uncertainty Telemetry Row */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-xl p-4">
                <span className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] block">
                  Confidence
                </span>
                <span className="font-mono-telemetry text-xl font-semibold text-[var(--ink-primary)]">
                  {(result.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-xl p-4">
                <span className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] block">
                  Entropy H(y|x)
                </span>
                <span className="font-mono-telemetry text-xl font-semibold text-[var(--ink-primary)]">
                  {result.entropy.toFixed(3)}
                </span>
              </div>
              <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-xl p-4">
                <span className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] block">
                  Epistemic MI
                </span>
                <span className="font-mono-telemetry text-xl font-semibold text-[var(--ink-primary)]">
                  {result.epistemic_uncertainty.toFixed(4)}
                </span>
              </div>
              <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-xl p-4">
                <span className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] block">
                  Latency
                </span>
                <span className="font-mono-telemetry text-xl font-semibold text-[var(--ink-primary)]">
                  {result.inference_ms.toFixed(0)} ms
                </span>
              </div>
            </div>

            {/* Interactive Grad-CAM++ Inspector */}
            <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-serif-display text-xl text-[var(--ink-primary)]">
                    Grad-CAM++ Lesion Localization
                  </h3>
                  <p className="text-xs text-[var(--ink-secondary)]">
                    Saliency map for predicted class{" "}
                    <span className="font-mono-telemetry font-semibold">
                      {result.predicted_class.toUpperCase()}
                    </span>
                  </p>
                </div>

                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setSideBySide((v) => !v)}
                    className="text-xs px-3 py-1.5 rounded-lg border border-[var(--border-hairline)] hover:bg-[var(--bg-subtle)] cursor-pointer"
                  >
                    {sideBySide ? "Blended View" : "Side-by-Side"}
                  </button>
                </div>
              </div>

              {sideBySide ? (
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-1.5 text-center">
                    <img
                      src={result.original_image_base64}
                      alt="Original lesion"
                      className="w-full max-w-[260px] aspect-square object-cover rounded-xl mx-auto border border-[var(--border-hairline)]"
                    />
                    <span className="text-xs font-mono-telemetry text-[var(--ink-muted)]">
                      Original (224×224)
                    </span>
                  </div>
                  <div className="space-y-1.5 text-center">
                    <img
                      src={result.gradcam_overlay_base64}
                      alt="Grad-CAM++ overlay"
                      className="w-full max-w-[260px] aspect-square object-cover rounded-xl mx-auto border border-[var(--border-hairline)]"
                    />
                    <span className="text-xs font-mono-telemetry text-[var(--ink-muted)]">
                      Grad-CAM++ Saliency
                    </span>
                  </div>
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="relative w-64 h-64 mx-auto rounded-xl overflow-hidden border border-[var(--border-hairline)]">
                    <img
                      src={result.original_image_base64}
                      alt="Original lesion"
                      className="w-full h-full object-cover"
                    />
                    <img
                      src={result.gradcam_overlay_base64}
                      alt="Grad-CAM++ overlay"
                      style={{ opacity: heatmapOpacity / 100 }}
                      className="absolute inset-0 w-full h-full object-cover transition-opacity"
                    />
                  </div>
                  <div className="max-w-xs mx-auto flex items-center gap-3 text-xs">
                    <span className="text-[var(--ink-secondary)] whitespace-nowrap">
                      Heatmap Opacity
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={heatmapOpacity}
                      onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                      className="w-full accent-[var(--accent-teal)]"
                    />
                    <span className="font-mono-telemetry w-10 text-right">{heatmapOpacity}%</span>
                  </div>
                </div>
              )}
            </div>

            {/* 7-Class Calibrated Probabilities */}
            <div className="bg-[var(--bg-card)] border border-[var(--border-hairline)] rounded-2xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="font-serif-display text-xl text-[var(--ink-primary)]">
                  Calibrated 7-Class Differential
                </h3>
                <span className="font-mono-telemetry text-xs text-[var(--ink-muted)]">
                  Temp T = {result.temperature.toFixed(2)}
                </span>
              </div>

              <div className="space-y-3">
                {result.probabilities.map((item) => {
                  const isHigh = item.risk === "high_risk";
                  const pct = (item.probability * 100).toFixed(1);
                  return (
                    <div key={item.code} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2">
                          <span className="font-mono-telemetry font-semibold uppercase text-[var(--ink-primary)]">
                            {item.code}
                          </span>
                          <span className="text-[var(--ink-secondary)]">{item.name}</span>
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                              isHigh
                                ? "bg-[var(--risk-high-soft)] text-[var(--risk-high)]"
                                : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                            }`}
                          >
                            {isHigh ? "High Risk" : "Low Risk"}
                          </span>
                        </div>
                        <span className="font-mono-telemetry font-semibold">{pct}%</span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all ${
                            isHigh ? "bg-[var(--risk-high)]" : "bg-[var(--accent-teal)]"
                          }`}
                          style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <p className="text-[11px] text-[var(--ink-muted)] pt-2 border-t border-[var(--border-hairline)]">
                {result.disclaimer}
              </p>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
