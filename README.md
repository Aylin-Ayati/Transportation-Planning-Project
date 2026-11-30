# Ride-Share Demand Analysis & Trip Distribution — Boston Uber/Lyft Data

Two-phase project for the **Transportation Planning** course at **Sharif University of Technology**, built on ~693k Uber and Lyft rides recorded in Boston (late Nov – mid Dec 2018).

| Phase | Focus | Notebook |
|---|---|---|
| **Phase 1** | Data cleaning, statistical analysis, and machine-learning models for **price prediction** and **rain classification** | [`phase1_price_prediction.ipynb`](phase1_price_prediction.ipynb) |
| **Phase 2** | **Origin–Destination (OD) analysis**, **trip distribution models** (Furness, Detroit, Fratar, Gravity), and **revenue optimization** with integer programming | [`phase2_trip_distribution_and_optimization.ipynb`](phase2_trip_distribution_and_optimization.ipynb) |

> The notebooks contain explanations in both English and Persian (Farsi).

---

## Dataset

The data is **not included** in this repository (the CSV is ~200 MB, above GitHub's file-size limit).

1. Download `rideshare_kaggle.csv` from the Kaggle dataset
   [Uber and Lyft Dataset Boston, MA](https://www.kaggle.com/brllrb/uber-and-lyft-dataset-boston-ma).
2. Place it in the repository root, next to the notebooks.

The dataset has 693,071 rows. Please check the dataset's license and terms on its Kaggle page before reusing it.

Zones used in the analysis (12): Back Bay, Beacon Hill, Boston University, Fenway, Financial District, Haymarket Square, North End, North Station, Northeastern University, South Station, Theatre District, West End.

---

## Phase 1 — Price Prediction & Statistical Analysis

**Pipeline**

1. **Cleaning & feature engineering** — dropped identifier columns and collinear weather variables, removed the 55,095 rows (≈8%) with missing `price`, extracted time features, log-transformed price and distance, one-hot encoded service name, cab type, source and destination.
2. **Statistical tests** — one-way ANOVA and Tukey HSD for price by service type (all pairs differ significantly except UberX–WAV); KS/Shapiro normality tests; IQR outlier removal (632,387 rows kept).
3. **Temporal patterns** — price over time, hour × weekday heatmaps, trip-count distributions, correlation analysis.
4. **PCA on weather data** — 5 components explain 81.0% of the variance.
5. **Rain classification** — Logistic Regression (90.1% accuracy) vs. Decision Tree (98.4% accuracy).
6. **Feature selection** — correlation, Lasso and Random Forest importance agree that **service type** and **trip distance** drive price.
7. **Regression models** on the 7 selected features, then hyper-parameter tuning (Grid Search vs. Taguchi) and a stacking ensemble.

**Price-prediction results** (test set, metrics in US dollars)

| Model | RMSE ($) | Adjusted R² |
|---|---|---|
| Linear Regression | 3.82 | 0.8101 |
| Neural Network (MLP) | 3.67 | 0.8246 |
| XGBoost | 3.63 | 0.8286 |
| Random Forest | 3.62 | 0.8292 |
| Stacking (RF + XGBoost + MLP) | 3.62 | 0.8292 |

![Model comparison](docs/figures/price_model_comparison.png)

Taguchi-based tuning reached the same accuracy as Grid Search (R² ≈ 0.80 on a 50k-row sample) while being roughly 1.9–4.4× faster. The stacking ensemble performs essentially the same as the best single model.

---

## Phase 2 — OD Analysis, Trip Distribution & Revenue Optimization

### Part 1 — OD matrix analysis
- Built the overall 12×12 OD matrix and heatmap.
- Built a separate OD matrix for each day of the week; ANOVA (p = 0.87) and Kruskal–Wallis (p = 0.52) tests on daily trip counts found no significant difference between weekdays.
- Checked system balance: total trip production equals total attraction (ΣOᵢ = ΣDⱼ = 693,071), and every zone is within ±0.05% of balance.

![OD matrix](docs/figures/od_matrix_heatmap.png)

### Part 2 — Trip distribution models
Future-year production/attraction targets were distributed over the base OD matrix with four methods:

| Method | Iterations to stop |
|---|---|
| Detroit | 2 |
| Fratar | 2 |
| Gravity — power function (β = 2) | 5 |
| Furness | 1000 (iteration limit) |
| Gravity — exponential function (β = 0.2) | 1000 (iteration limit) |

The gravity models use the mean ride price as the cost matrix.

![Convergence comparison](docs/figures/distribution_models_convergence.png)

### Part 3 — Revenue optimization
A mixed-integer linear program (`scipy.optimize.milp`) chooses the number of trips on each route, for every weekday (Mon–Fri) and 6-hour time slot, to **maximize revenue** subject to a daily distance budget of 20 km and demand upper bounds taken from the OD matrix. The optimal weekly revenue is **$2,963.96**, and one heatmap per day and time slot is produced.

---

## Notes & Limitations

- **Targets are not balanced.** The future-year totals differ (Σ production = 689,509 vs. Σ attraction = 694,690), so Furness and the exponential gravity model cannot satisfy both sets of targets and stop at the iteration limit.
- **Stopping rule.** Detroit and Fratar stop when growth factors are within 1% of 1, so some residual row/column errors remain (up to about 600 trips for Detroit).
- **Short data window.** The data covers only a few weeks, so some weekdays are observed on just 2–4 distinct dates.
- **OD structure.** The base OD matrix has many structural zeros (each zone connects to only some of the other zones), which affects the distribution models.
- **Optimization result.** With the 20 km budget the optimum concentrates on a few short, high-revenue-per-km routes.

---

## How to Run

Requires Python 3.10+ (developed with Python 3.12).

```bash
git clone <repo-url>
cd <repo-folder>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put rideshare_kaggle.csv in this folder, then:
jupyter notebook
```

Run the notebooks top to bottom. Phase 1 saves intermediate cleaned CSV files (`rideshare_kaggle_CLEAN*.csv`) and Phase 2 saves heatmap images and CSV tables to the working folder; these generated files are listed in `.gitignore`.

## Repository Structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── phase1_price_prediction.ipynb
├── phase2_trip_distribution_and_optimization.ipynb
└── docs/
    └── figures/
```

## Authors

Zahra Hafezi & Aylin Ayati — Sharif University of Technology
