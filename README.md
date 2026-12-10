# Skin Lesion Classification on HAM10000 (ML2 Lab Project)

**Author:** Md Sameul Hasan (`ID: 232-35-334`)  
**Course:** Machine Learning Driven Data Analysis II (Lab Project)

## Project Structure
- `notebooks/HAM10000_Simple_Lab_Project.ipynb` — Complete self-contained notebook (EDA, preprocessing, `SimpleCNN` from scratch, `ResNet18` transfer learning, loss/accuracy curves, confusion matrices, comparison chart, and sample predictions)
- `scripts/download_data.py` — Downloads HAM10000 and creates leakage-free `lesion_id`-grouped splits (`data/splits/splits.csv`)
- `report/simple_lab_report.tex` — Clean IEEE LaTeX lab report template
- `docs/SIMPLE_VIVA_CHEATSHEET.md` — 15 concise Q&As for Lab Viva preparation

## Setup & Run

1. **Create environment & install packages:**
   ```bash
   uv venv --python 3.12
   uv pip install -r <(python3 -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))")
   ```
   *(Or if `.venv` is already set up, just select `.venv` as your Jupyter kernel.)*

2. **Download HAM10000 & build splits (if `data/splits/splits.csv` is not already present):**
   ```bash
   HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/download_data.py --source hf
   ```

3. **Run the Lab Notebook:**
   Open `notebooks/HAM10000_Simple_Lab_Project.ipynb` in VS Code / Jupyter, select the `.venv` Python 3.12 kernel, and click **Run All**.
