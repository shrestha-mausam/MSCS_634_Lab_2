# MSCS 634 – Lab 2: Classification Using KNN and RNN

## Purpose
This lab investigates supervised classification on the scikit-learn Wine dataset. The notebook walks through dataset exploration, data preparation, and the evaluation of two distance-based classifiers: K-Nearest Neighbors (KNN) and Radius Neighbors (RNN).

## Key Insights
- KNN achieved strong accuracy (≥0.97) across the tested neighborhood sizes and reached 1.00 accuracy once the neighborhood size exceeded ten neighbors.
- RNN performance declined as the radius widened (roughly 0.72 → 0.67), suggesting that large radii diluted class boundaries by including dissimilar points.
- Visualizing both accuracy curves helped confirm that fixed-neighbor approaches were better suited to the Wine dataset’s well-separated clusters.

## Challenges and Decisions
- Radius Neighbors required explicitly handling samples with no nearby neighbors. Using `outlier_label="most_frequent"` prevented prediction errors when the radius was too small.
- Feature scaling was applied to ensure distance computations remained meaningful for KNN; the same standardized features were reused when comparing RNN to keep results consistent.
- Establishing a project-specific virtual environment (`.venv`) ensured the notebook had isolated dependencies and a reproducible kernel configuration.

## Setup & Installation
1. Ensure Python 3.13 (or the version specified in `requirements.txt`) is installed.
2. Create a virtual environment and activate it:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install project dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Register the virtual environment as a Jupyter kernel (optional if you prefer to select it manually):
   ```
   python -m ipykernel install --user --name mscs634_lab2 --display-name "Python (.venv)"
   ```

## How to Run
1. Launch Jupyter Lab or Notebook from the project root:
   ```
   jupyter notebook
   ```
2. Open `notebook.ipynb`.
3. Select the `Python (.venv)` kernel if it is not already active.
4. Run each cell sequentially to reproduce the data exploration, model evaluations, and plots.

## Dependency Summary
All required packages are listed in `requirements.txt`. Key packages include:
- `pandas`, `numpy` for data handling and numerical operations.
- `scikit-learn` for dataset loading, preprocessing, and the KNN/RNN classifiers.
- `matplotlib` for visualizing accuracy trends.
- `ipykernel`, `ipython`, and `jupyter_client` to support running the notebook inside the virtual environment.

