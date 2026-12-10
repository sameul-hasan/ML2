# Lab Theory, Model Selection Justification & Viva Preparation Guide

This guide covers all conceptual, mathematical, and implementation theory required for the **Lab Report (25 Marks)**, **Lab Performance (20 Marks)**, and **Lab Final Examination & Viva (20 Marks)**.

---

## 1. Problem Statement & Clinical Motivation
Pigmented skin lesions — particularly **Melanoma (`mel`)**, **Basal Cell Carcinoma (`bcc`)**, and **Actinic Keratoses (`akiec`)** — carry high morbidity if missed early. Deep learning models trained on dermatoscopy datasets face three critical clinical failure modes:
1. **Severe Class Imbalance (~58:1 in HAM10000):** Benign nevi (`nv`) make up ~67% of the dataset, while dermatofibroma (`df`) is ~1.1%. A naive classifier can achieve >75% raw accuracy while missing rare malignancies.
2. **Patient/Lesion Data Leakage:** HAM10000 contains multiple images of the same physical lesion (`lesion_id`). Random image-level splitting leaks the same lesion across train and test sets, artificially inflating accuracy.
3. **Uncalibrated Overconfidence:** Standard softmax networks often output 95%+ confidence even on ambiguous or out-of-distribution lesions, making unsafe automated decisions instead of referring the patient to a dermatologist.

---

## 2. Dataset & Leakage-Free Partitioning (`scripts/download_data.py`)
- **Dataset:** HAM10000 (10,015 dermatoscopic RGB images, 7 diagnostic classes, plus tabular clinical metadata: `age`, `sex`, `localization`, `dx_type`).
- **Partitioning:** We use `StratifiedGroupKFold` grouped strictly by `lesion_id` to create **70% train / 15% validation / 15% test** splits.
  - **Stratified:** Preserves the 7-class label proportions across splits.
  - **Grouped:** Guarantees $\text{Lesions}(\text{Train}) \cap \text{Lesions}(\text{Val}) = \emptyset$ and $\text{Lesions}(\text{Train}) \cap \text{Lesions}(\text{Test}) = \emptyset$.

---

## 3. Model Architectures & Selection Justification (`ml/models.py`)
We compare **four distinct deep learning paradigms** on identical splits:

1. **Custom Residual CNN (`CustomCNN` — From-Scratch Baseline):**
   - 5-block residual CNN (`32 -> 64 -> 128 -> 256 -> 384` channels) with BatchNorm, GELU, skip connections, AdaptiveAvgPool2d, and MC-Dropout-compatible classification head.
   - *Why include it?* Establishes how far a compact domain-specific CNN trained from scratch can reach without ImageNet pretraining.
2. **DenseNet-121 (`densenet121` — Classic Medical CNN):**
   - Dense connectivity concatenates feature maps from all preceding layers, encouraging feature reuse and strong gradient flow.
   - *Why include it?* Historically one of the strongest CNN baselines for dermatoscopy and chest X-ray classification.
3. **Swin Transformer Tiny (`swin_tiny_patch4_window7_224` — Hierarchical ViT):**
   - Splits images into $4 \times 4$ patches and computes **Shifted-Window Multi-Head Self-Attention** across hierarchical stages.
   - *Why include it?* Captures long-range global lesion asymmetry and border irregularity without full quadratic attention cost, contrasting transformer inductive bias against CNNs.
4. **Proposed `DermTriageNet` (ConvNeXt-Tiny + Clinical Metadata Gated Fusion):**
   - Combines a modern **ConvNeXt-Tiny** visual backbone ($7 \times 7$ depthwise convolutions, LayerNorm) with a **2-layer Metadata MLP** encoding standardized age, missing-age indicator, sex, and 15 anatomical sites (`META_DIM = 20`).
   - **Gated Cross-Modal Fusion:**
     $$g = \sigma(W_g [v ; m] + b_g), \qquad z = v + g \odot \tilde{m}$$
   - *Why gated fusion instead of naive concatenation?* If clinical metadata is missing or noisy during deployment, the learned sigmoid gate $g \in (0, 1)^{256}$ suppresses uninformative metadata dimensions while preserving visual features $v$.

---

## 4. Imbalance-Aware Optimization (`ml/losses.py`)
We compare standard Cross-Entropy against **Class-Balanced Focal Loss** (Cui et al., CVPR 2019):
- **Effective Number of Samples:** $E_n = \frac{1 - \beta^n}{1 - \beta}$ ($\beta = 0.999$), which models diminishing returns as sample count $n$ grows.
- **Class Weight:** $\alpha_y \propto \frac{1 - \beta}{1 - \beta^{n_y}}$.
- **Focal Modulating Factor:** $(1 - p_t)^\gamma$ ($\gamma = 2.0$) down-weights easy majority-class examples (`nv`) and focuses gradient updates on hard, borderline lesions.

---

## 5. Uncertainty Quantification, Calibration & Selective Triage (`ml/uncertainty.py`)
1. **Monte Carlo (MC) Dropout:**
   - At inference, BatchNorm/LayerNorm remain in `.eval()` mode while `nn.Dropout` layers remain in `.train()` mode for $T=20$ stochastic forward passes.
   - **Predictive Entropy (Total Uncertainty):**
     $$H(y|x) = -\sum_{c=1}^{C} \hat{p}_c \log \hat{p}_c, \quad \hat{p} = \frac{1}{T}\sum_{t=1}^{T} p^{(t)}$$
   - **Epistemic Uncertainty (Mutual Information / BALD):**
     $$I(y; w \mid x) = H(y|x) - \frac{1}{T}\sum_{t=1}^{T} H(y \mid x, w^{(t)})$$
2. **Post-Hoc Temperature Scaling:**
   - Fits a single scalar $\tau > 0$ via L-BFGS on validation logits to minimize Negative Log-Likelihood (NLL) without changing argmax accuracy: $\text{softmax}(z / \tau)$.
3. **Calibration Metrics:**
   - **Expected Calibration Error (ECE):** Weighted average of $|\text{acc}(B_m) - \text{conf}(B_m)|$ across $M=15$ confidence bins.
   - **Brier Score:** Mean squared error between predicted probability vectors and one-hot labels.
4. **Selective Referral Policy:**
   - Flags lesions with high entropy ($H > 0.75$) or low confidence ($< 0.70$) as `REFER_TO_SPECIALIST`, and evaluates accuracy/sensitivity gains across referral coverages.

---

## 6. Explainable AI: Grad-CAM++ & Faithfulness (`ml/explainability.py`)
- **Grad-CAM++:** Uses second- and third-order gradient terms to weight spatial feature maps, handling multiple lesion structures better than standard Grad-CAM. Supports both `(B, C, H, W)` CNN tensors and `(B, H, W, C)` Swin Transformer tensors.
- **Quantitative Faithfulness:** Measures **Insertion AUC** (gradually revealing top salient pixels — higher is better) and **Deletion AUC** (gradually masking top salient pixels — lower is better).

---

## 7. Evaluation Metrics & Statistical Rigor (`ml/evaluate.py`)
- **Primary Metrics:** Balanced Accuracy, Macro-F1 (checkpoint selection criterion), Macro-AUROC, and **High-Risk Sensitivity** (recall on `mel`, `bcc`, `akiec`).
- **Bootstrap Confidence Intervals:** 1,000-sample non-parametric bootstrap for 95% CIs.
- **Subpopulation Slice Analysis:** Evaluates accuracy and Macro-F1 across `sex`, `age` buckets (`<40`, `40–60`, `60+`), and top anatomical `localization` sites.

---

## 8. Limitations & Future Work
1. **Skin-Tone Representation Bias:** HAM10000 predominantly contains lighter Fitzpatrick skin types; external validation on **Fitzpatrick17k** and **ISIC 2020** is needed.
2. **Clinical Clearance:** Designed strictly as a triage decision-support prototype, not a standalone diagnostic device.
3. **Future Work:** Ensembling Swin + ConvNeXt, conformal prediction for distribution-free coverage guarantees, and longitudinal lesion tracking.

---

## 9. 20 Lab Viva Questions & Model Answers

1. **Q: Why is raw accuracy misleading on HAM10000?**
   A: `nv` alone is ~67% of the dataset (58:1 imbalance vs. `df`). A model ignoring rare classes can get high accuracy while failing on melanoma/BCC. We optimize and select checkpoints using **Macro-F1** and **Balanced Accuracy**.
2. **Q: How did you prevent data leakage in HAM10000?**
   A: Multiple images can share the same `lesion_id`. We used `StratifiedGroupKFold` grouped by `lesion_id` and asserted zero `lesion_id` overlap across train, val, and test splits.
3. **Q: Explain Class-Balanced Focal Loss.**
   A: It weights each class inversely by its effective number of samples $E_n = (1-\beta^n)/(1-\beta)$ and multiplies cross-entropy by $(1-p_t)^\gamma$ to focus learning on hard, rare samples.
4. **Q: Why does `DermTriageNet` use gated fusion instead of simple concatenation?**
   A: A learned sigmoid gate $g = \sigma(W_g[v;m]+b_g)$ controls how much metadata modifies visual features, so missing or uninformative metadata cannot corrupt image predictions.
5. **Q: How do you handle missing `age`, `sex`, or `localization` at inference?**
   A: `encode_metadata` uses a standardized age + explicit `missing_age` flag and `"unknown"` categories for one-hot sex/localization, producing a fixed 20-D vector.
6. **Q: How does Monte Carlo Dropout work at test time?**
   A: We keep BatchNorm/LayerNorm in `.eval()` mode (`enable_mc_dropout`) and turn only `nn.Dropout` layers to `.train()` for $T=20$ stochastic forward passes.
7. **Q: What is the difference between Predictive Entropy and Mutual Information?**
   A: Predictive entropy $H(y|x)$ measures total uncertainty (aleatoric + epistemic); Mutual Information $H(y|x) - \mathbb{E}[H(y|x,w)]$ isolates **epistemic** (model) uncertainty.
8. **Q: What does Temperature Scaling do, and does it change accuracy?**
   A: It divides logits by a single scalar $\tau$ fitted on validation NLL via L-BFGS. Because $\tau > 0$ is monotonic, argmax predictions (accuracy) stay identical while probability calibration (ECE) improves.
9. **Q: What is Expected Calibration Error (ECE)?**
   A: It bins predictions by confidence and takes the weighted average of $|\text{accuracy} - \text{confidence}|$ per bin. Lower ECE means predicted probabilities match true correctness rates.
10. **Q: How does the Selective Referral Curve work?**
    A: We sort test samples by ascending uncertainty and measure accuracy and high-risk sensitivity at decreasing coverages (e.g., 100% down to 50%), simulating referring uncertain cases to a dermatologist.
11. **Q: Why compare CNNs (`DenseNet-121`, `ConvNeXt`) against `Swin-Tiny`?**
    A: CNNs have strong local translation equivariance for dermatoscopic textures, while Swin-Tiny uses shifted-window self-attention to model global lesion asymmetry.
12. **Q: Why is `Grad-CAM++` preferred over vanilla `Grad-CAM`?**
    A: Grad-CAM++ uses higher-order gradient weighting ($\alpha_{kc}^{ij}$), producing sharper localization when multiple lesion sub-regions contribute to a prediction.
13. **Q: How did you adapt `Grad-CAM++` for Swin Transformer?**
    A: Swin's final stage outputs channels-last `(B, H, W, C)` tensors rather than `(B, C, H, W)`. Our `_to_bchw` helper detects this and permutes to `(B, C, H, W)` before computing CAMs.
14. **Q: What are Insertion and Deletion AUC?**
    A: Faithfulness metrics: Insertion AUC reveals the most salient pixels first (higher = better); Deletion AUC masks them first (lower = better).
15. **Q: Why do you report 1,000-sample Bootstrap 95% CIs?**
    A: Point estimates on a single test split can be noisy; bootstrapping quantifies statistical uncertainty for fair model comparison.
16. **Q: What is High-Risk Sensitivity?**
    A: Recall specifically on malignant/pre-malignant classes (`mel`, `bcc`, `akiec`), ensuring dangerous lesions are not misclassified as benign.
17. **Q: Why use `AdamW` + `CosineAnnealingLR` + differential learning rates?**
    A: `AdamW` decouples weight decay from adaptive gradients, `CosineAnnealingLR` smoothly decays LR, and a smaller backbone LR (`1e-4`) vs. head LR (`3e-4`) prevents destroying pretrained features.
18. **Q: Why did you perform subpopulation slice analysis?**
    A: To audit fairness and failure modes across `age` groups, `sex`, and anatomical `localization` sites.
19. **Q: How does the FastAPI + Next.js app work if a checkpoint isn't trained yet?**
    A: `backend/main.py` automatically loads trained checkpoints from `artifacts/checkpoints/` when present, or falls back cleanly to preview mode (`is_demo_weights=True`) so the UI and API remain testable.
20. **Q: What is the biggest limitation of HAM10000 for real-world deployment?**
    A: Limited skin-tone diversity (predominantly lighter skin phototypes) and lack of external multi-center validation.
