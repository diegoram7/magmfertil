# MagmFertil - Magmatic Fertility Estimation (Under Development)

**MagmFertil** is a geochemistry-driven machine learning pipeline designed to estimate the **magmatic fertility** of intermediate-to-felsic magmas. It identifies geochemical conditions favorable for Copper-Gold (Cu-Au) transport and concentration using whole-rock geochemical data.

---

## Key Features

*   **Advanced Preprocessing**: Includes automatic major oxide normalization to a **100% anhydrous basis**, stoichiometric **FeO\* derivation**, and strict unit validation (QA/QC).
*   **Pseudo-Labeling System**: Implements a robust 3-axis geological framework (Pressure, Oxidation, Subduction Signature) to generate training labels without relying on known deposits.
*   **Geologically Meaningful ML**: Uses a strict geochemical whitelist for feature selection, eliminating spatial bias and data leakage.
*   **Advanced Modeling**: Employs **XGBoost** with multiclass probability calibration, optimized for severely imbalanced datasets.
*   **Interpretability**: Integrated with **SHAP** (including KernelExplainer fallbacks) using the latest API for multiclass explanations.
*   **Geochemical Standards**: REE normalization explicitly uses **McDonough & Sun (1995)** chondrite values.
*   **Visualization**: Generates interactive **Folium Maps**, normalized **Spider Diagrams** (REE), and SHAP feature importance plots.

---

## Methodology: The 3-Axis System

The model classifies samples into **High**, **Medium**, and **Low** fertility based on three primary geochemical proxies:

1.  **Axis 1: Crustal Thickness / Pressure**: High $Sr/Y$ and $La/Yb$ ratios, indicative of garnet-stable depths (>35-40 km) and suppressed plagioclase fractionation.
2.  **Axis 2: Oxidation State ($fO_2$)**: Low $V/Sc$ ratios. In oxidized magmas, vanadium is sequestered by early magnetite fractionation, leading to V-depletion in evolved fertile melts.
3.  **Axis 3: Fertile Subduction Signature**: High $Ba/Nb$ and $Sr/Nb$ ratios, indicative of fluid-rich metasomatized mantle sources typical of arc environments.

---

## Project Structure

```text
Magmfertil/
├── data/               # Raw geochemical datasets (CSV)
├── notebooks/          # Development and exploration notebooks
├── results/            # Pipeline outputs (CSV, Maps, Plots)
├── src/                # Modular source code
│   ├── preprocessing.py # Anhydrous normalization, FeO* derivation, QA/QC
│   ├── geochem.py       # McDonough & Sun (1995) REE normalization & ratios
│   ├── labeling.py      # 3-Axis pseudo-labeling engine (V/Sc depletion logic)
│   ├── features.py      # Geochemical feature selection (Leakage prevention)
│   ├── models.py        # Balanced CV, XGBoost Multiclass, and SHAP logic
│   └── visualization.py # Folium, Matplotlib, and Plotly tools
├── scripts/            # Auditing and verification scripts
├── main.py             # Main entry point (Orchestrator)
└── requirements.txt     # Python dependencies
```

---

## Getting Started

### Prerequisites
*   Python 3.10+
*   Virtual environment (recommended)

### Installation
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Pipeline
Place your dataset in `data/` (default: `Zapata&Rodriguez_2020.csv`) and run:
```bash
python main.py
```

### Interactive Development
Use the provided notebook for step-by-step analysis:
`notebooks/01_MagmFertil_Development.ipynb`

---

## Outputs
*   `magmfertil_results.csv`: Original data appended with Fertility Scores and Classes.
*   `fertility_map.html`: Interactive map of samples.
*   `spider_diagram.png`: REE patterns grouped by fertility class.
*   `shap_summary.png`: Feature importance for the 'High' fertility class.
