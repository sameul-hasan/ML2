export interface ClassProbability {
  code: string;
  name: string;
  risk: "high_risk" | "low_risk" | string;
  note: string;
  probability: number;
}

export interface ModelStatus {
  name: string;
  display_name: string;
  architecture: string;
  has_checkpoint: boolean;
  checkpoint_path: string | null;
}

export interface TriageResponse {
  model_used: string;
  is_demo_weights: boolean;
  temperature: number;
  predicted_class: string;
  predicted_name: string;
  risk_tier: string;
  confidence: number;
  entropy: number;
  epistemic_uncertainty: number;
  triage_action: "HIGH_RISK_PRIORITY" | "REFER_TO_SPECIALIST" | "AUTO_TRIAGE_LOW_RISK" | string;
  triage_reason: string;
  probabilities: ClassProbability[];
  gradcam_overlay_base64: string;
  original_image_base64: string;
  inference_ms: number;
  disclaimer: string;
}

export interface EvalRunMetrics {
  model: string;
  checkpoint: string;
  temperature: number;
  mc_samples: number;
  n_test: number;
  metrics: {
    accuracy: number;
    balanced_accuracy: number;
    macro_f1: number;
    weighted_f1: number;
    macro_auroc: number;
    high_risk_sensitivity: number;
    ece: number;
    brier_score: number;
    mean_entropy: number;
    mean_epistemic_mi: number;
  };
  bootstrap_ci95: {
    accuracy_ci95: [number, number];
    balanced_accuracy_ci95: [number, number];
    macro_f1_ci95: [number, number];
    high_risk_sensitivity_ci95: [number, number];
  };
}
