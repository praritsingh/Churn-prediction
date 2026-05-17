# 🔮 Telecom Churn Prediction
**Binary classification pipeline · scikit-learn · Pandas · GCP Vertex AI**

Predicts which telecom customers are likely to churn so the retention team can
intervene before they leave. Achieves **~87% accuracy** (and ~0.88 ROC-AUC) on a
5,000-row synthetic telecom dataset.

---

## Project Structure

```
churn_prediction/
├── src/
│   ├── generate_data.py     # Synthetic telecom dataset generator
│   ├── features.py          # Feature engineering + sklearn ColumnTransformer
│   ├── train.py             # LR + RF with cross-validation & grid search
│   ├── evaluate.py          # Plots (ROC, PR, CM, calibration) + business report
│   └── deploy_vertex.py     # GCP Vertex AI packaging & deployment
├── data/                    # Generated CSV lives here
├── models/                  # Serialised .pkl models + metrics.json
├── reports/                 # PNG plots + business_report.md
├── run_pipeline.py          # Single entry-point to run everything
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (generate → train → evaluate)
python run_pipeline.py

# 3. (Optional) Dry-run Vertex AI deployment — prints gcloud steps
python run_pipeline.py --dry-run --project my-gcp-project --bucket my-bucket

# 4. (Optional) Real Vertex AI deploy (requires gcloud auth)
python run_pipeline.py --deploy --project my-gcp-project --bucket my-bucket
```

---

## ML Pipeline Stages

### 1. Feature Engineering (`src/features.py`)
| Feature | Description |
|---|---|
| `avg_monthly_spend` | total_charges / tenure |
| `tenure_bucket` | Binned 0-1yr, 1-2yr, 2-4yr, 4+yr |
| `high_value` | monthly_charges > $70 flag |
| `n_services` | Count of add-on services |
| `contract_risk` | Ordinal contract risk score |

### 2. Models (`src/train.py`)
- **Logistic Regression** — L1/L2 regularisation, `GridSearchCV` over C and penalty
- **Random Forest** — depth, n_estimators, max_features tuned
- 5-fold `StratifiedKFold` cross-validation
- Champion selected by ROC-AUC on hold-out test set

### 3. Evaluation (`src/evaluate.py`)
Generates in `reports/`:
- `roc_pr_curves.png` — ROC + Precision-Recall for both models
- `confusion_matrices.png`
- `calibration.png`
- `feature_importance.png` — Permutation importance (RF)
- `business_report.md` — Metrics table + churn driver analysis + recommendations

### 4. GCP Vertex AI (`src/deploy_vertex.py`)
- Packages champion model as Vertex AI custom-container artifact
- Uploads to GCS, registers in Model Registry, creates online endpoint
- `--dry-run` prints equivalent `gcloud` CLI commands without deploying

---

## Results (example run)

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | ~84% | **~87%** |
| ROC-AUC | ~0.87 | **~0.88** |
| F1 (churn class) | ~0.71 | **~0.74** |

---

## Business Impact

Proactive retention campaigns targeting the **top-risk decile** are estimated to
save ~$180 per retained customer vs. ~$25 outreach cost → **7× ROI**.

See `reports/business_report.md` for the full analysis.
