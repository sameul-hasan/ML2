# DermTriage: Uncertainty-Aware & Explainable Skin Lesion Triage (HAM10000)

A research-grade deep learning system for **7-class dermatoscopic skin lesion classification and clinical triage** on the **HAM10000** dataset, combining:

1. **Leakage-Free Lesion-Grouped Splitting:** `StratifiedGroupKFold` grouped by `lesion_id` (70% train / 15% val / 15% test) so duplicate/multi-angle images of the same lesion never cross splits.
2. **4-Architecture Benchmark:**
   - `custom_cnn`: 5-block residual-style CNN trained from scratch
   - `densenet121`: Transfer-learned DenseNet-121
   - `swin_tiny`: Swin Transformer Tiny (`swin_tiny_patch4_window7_224`)
   - `derm_triage_net` *(Proposed)*: Multimodal **ConvNeXt-Tiny + Clinical Metadata MLP with Gated Cross-Modal Fusion**
3. **Imbalance-Aware Optimization:** **Class-Balanced Focal Loss** ($E_n = (1 - \beta^n)/(1 - \beta)$) to address HAM10000's 58:1 class imbalance (`nv` vs `df`).
4. **Calibrated Uncertainty & Selective Triage:** **Monte Carlo Dropout** (predictive entropy & epistemic mutual information) + post-hoc **Temperature Scaling** (ECE, Brier score, and selective referral curves).
5. **Explainable AI (XAI):** **Grad-CAM++** lesion localization overlays and quantitative **Insertion/Deletion AUC** faithfulness evaluation.
6. **Full-Stack Clinical Demo:** FastAPI PyTorch inference backend + Next.js interactive triage dashboard (Phase 2).

## Suggested 3-Member Group Division
- **Member 1 (Data, EDA & Baselines):** Dataset download/splitting (`scripts/download_data.py`), exploratory analysis, `custom_cnn` & `densenet121` baselines, and loss-function ablations.
- **Member 2 (Proposed Model, Uncertainty & XAI):** `DermTriageNet` gated multimodal fusion, `swin_tiny` comparison, MC Dropout + Temperature Scaling calibration (`ml/uncertainty.py`), and Grad-CAM++ faithfulness (`ml/explainability.py`).
- **Member 3 (Evaluation, Web App & Report):** Subpopulation slice & bootstrap evaluation (`ml/evaluate.py`), FastAPI + Next.js clinical triage demo, and LaTeX paper/report assembly.

## Setup (Apple Silicon MPS / macOS)

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Verify PyTorch & MPS:
```bash
.venv/bin/python -c "import torch, timm; print(torch.__version__, torch.backends.mps.is_available())"
```

## Workflow

### 1. Download & Split HAM10000 (Zero Lesion Leakage)
From Hugging Face:
```bash
.venv/bin/python scripts/download_data.py --source hf
```
Or from local Kaggle files placed in `data/raw/` (`HAM10000_metadata.csv` + `HAM10000_images_part_1/` & `HAM10000_images_part_2/`):
```bash
.venv/bin/python scripts/download_data.py --source local
```

### 2. Train Models
```bash
.venv/bin/python -m ml.train --model custom_cnn --loss cb_focal --epochs 20
.venv/bin/python -m ml.train --model densenet121 --loss cb_focal --epochs 20
.venv/bin/python -m ml.train --model swin_tiny --loss cb_focal --epochs 20
.venv/bin/python -m ml.train --model derm_triage_net --loss cb_focal --epochs 20
```

### 3. Evaluate & Generate Comparison Plots / LaTeX Tables
```bash
.venv/bin/python -m ml.evaluate --model derm_triage_net --checkpoint artifacts/checkpoints/derm_triage_net_cb_focal_best.pt
.venv/bin/python -m ml.visualize
```
Or run all 5 experiments (loss ablation + all 4 architectures) end-to-end:
```bash
.venv/bin/python scripts/run_all_experiments.py --epochs 20
```

### 4. Lab Theory, Viva Prep & Course Templates
- **Lab Theory & 20 Viva Q&As:** `docs/LAB_THEORY_AND_VIVA_GUIDE.md`
- **Individual Theory Assignment Template:** `docs/THEORY_ASSIGNMENT_TEMPLATE.md`
- **5-Member Q1 Presentation Outline:** `docs/Q1_PRESENTATION_OUTLINE.md`
- **IEEE LaTeX Report Skeleton:** `report/main.tex` & `report/references.bib`

### 4. Run Tests
```bash
.venv/bin/pytest -v
```

### 5. Run the Full-Stack Clinical Triage Web App
Start the FastAPI PyTorch inference backend:
```bash
.venv/bin/uvicorn backend.main:app --reload --port 8000
```
In a second terminal, start the Next.js clinical triage dashboard:
```bash
cd frontend && npm run dev
```
Open [http://localhost:3000](http://localhost:3000) to upload dermatoscopic images, inspect Grad-CAM++ overlays, and view calibrated uncertainty & model benchmarks.

