# CrediLens AI

**Explainable Credit Risk Assessment Using Interpretable ML**

CrediLens AI is a Streamlit web application that estimates a loan applicant's probability of default with
interpretable machine-learning models and explains every estimate: which inputs raised the risk, which
lowered it, and by how much. It is a decision-support and educational tool, **not** a bank-approved lending system.

> Made by Akhankhya and Team

---

## Problem statement

Credit-scoring models are often accurate but opaque. Applicants, analysts and regulators need to know *why*
a score was produced. CrediLens AI shows how an interpretable pipeline can predict credit risk while keeping
every prediction transparent, and how to evaluate it honestly (with attention to recall on the default class).

## Features

| Area | What it does |
|---|---|
| Landing page | Branding, capabilities, calls to action, and a worked example computed live by the model |
| Dashboard | Session totals (low / moderate / high risk, average risk), risk distribution, applicant history with CSV download, model performance metrics. Shows an empty state until an assessment exists |
| Credit Assessment | Validated applicant form, default probability gauge, risk category, plain-language explanation and factor chart |
| Model Insights | Model comparison, accuracy / precision / recall / F1 / ROC-AUC, confusion matrix, ROC curve, threshold sweep, global SHAP and permutation importance, dataset card |
| Data Upload | Upload a CSV, get validation feedback (columns, types, missing values, target, invalid values), train a model on it for the session |
| About | Method, limits and credits |
| Sidebar | Adjustable Low / High risk thresholds that apply across the whole app |

## Technology stack

Python 3.10-3.12 · Streamlit · pandas · NumPy · scikit-learn · SHAP · Plotly · Matplotlib · joblib

## Project architecture

```
CrediLens-AI/
├── app.py                    # entry point: theme, navigation, sidebar, landing page
├── train_model.py            # command-line training script
├── requirements.txt          # runtime dependencies
├── requirements-dev.txt      # + pytest
├── setup_guide.txt           # step-by-step Windows guide
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Credit_Assessment.py
│   ├── 3_Model_Insights.py
│   ├── 4_Data_Upload.py
│   └── 5_About.py
├── src/
│   ├── config.py             # schema, thresholds, labels, palette
│   ├── data_loader.py        # synthetic data, CSV reading, dataset validation
│   ├── preprocessing.py      # feature engineering + ColumnTransformer pipeline
│   ├── model_training.py     # candidate models, CV, selection, bundle creation
│   ├── prediction.py         # save/load, applicant validation, risk classification
│   ├── explainability.py     # SHAP / fallback explanations, plain-language summary
│   ├── evaluation.py         # metrics, ROC, threshold sweep
│   ├── charts.py             # Plotly figures
│   ├── history.py            # session history + CSV export
│   └── ui.py                 # CSS, components, cached model access
├── assets/                   # style.css, logo.svg
├── data/                     # README + small synthetic sample CSV
├── models/                   # saved demo model + README
├── tests/                    # pytest suite (44 tests)
└── .streamlit/config.toml    # dark theme and server settings
```

Data flow: raw applicant fields → `add_engineered_features` → `ColumnTransformer` (impute, scale, one-hot) →
estimator, all inside **one scikit-learn `Pipeline`**. The same pipeline object is used to train, to score on the
test set and to score a new applicant, so training and prediction preprocessing cannot diverge.

## Machine-learning methodology

- **Features (10 inputs):** age, employment status, employment duration, annual income, loan amount, loan duration,
  credit history, monthly obligations, number of existing loans, savings level.
- **Engineered features:** loan-to-income, loan repayment burden (monthly instalment ÷ monthly income),
  obligations burden, log income and log loan amount. These are stateless row-wise calculations, so they cannot leak
  information between rows.
- **Preprocessing:** median imputation + standard scaling for numbers; most-frequent imputation + one-hot encoding
  (unseen categories ignored) for categories. All fitted on training data only.
- **Split:** stratified 80/20 train/test split (`random_state=42`). The test set is never used for fitting or selection.
- **Candidates:** Logistic Regression, Decision Tree (depth 5), Random Forest (150 trees, depth 8, optional comparison).
- **Selection:** 5-fold stratified cross-validation ROC-AUC on the training split. The *most interpretable* model within
  0.01 AUC of the best is selected (logistic regression < decision tree < random forest). Accuracy alone is never used.
- **Risk categories:** the predicted default probability is mapped with two configurable thresholds
  (default: Low below 15%, High from 35%, Moderate in between). Lower the high threshold to trade precision for recall on defaults.

## Dataset information

No real banking data ships with the project. The demo uses a **synthetic, seeded simulation**
(`src/data_loader.py`): outcomes are drawn from a noisy logistic relationship between affordability ratios, credit
history, employment and savings, with a small share of values deliberately left missing to exercise imputation.

- **Source:** generated by this repository · **Licence:** MIT, as the rest of the project
- **Target:** `default` - 1 = defaulted (high-risk outcome), 0 = repaid (about 28% positives)
- **Not real:** results on this data say how the pipeline behaves, not how real borrowers behave.

To use real data, map it to the columns in [`data/README.md`](data/README.md) and upload it in the app or train from the command line.

## Model evaluation methodology

Metrics are computed on the held-out test set from stored predictions, at the high-risk threshold selected in the sidebar:
accuracy, precision, recall, F1 (all for the default class), ROC-AUC, confusion matrix and ROC curve. A threshold sweep shows the
recall/precision trade-off. Nothing is hard-coded; the app displays whatever the saved model measured.

For reference, the bundled demo model (synthetic data, default threshold 0.35, `python train_model.py`) measured about
**ROC-AUC 0.79, recall 0.55, precision 0.58, accuracy 0.76**. Exact values can shift slightly with library versions.

## Explainable-AI methodology

- **Logistic regression (default winner):** SHAP `LinearExplainer`, giving exact log-odds contributions per feature
  (with a mathematically identical coefficient-based fallback if SHAP is unavailable).
- **Tree models:** SHAP `TreeExplainer` (probability units).
- **Last-resort fallback:** single-feature occlusion (change in predicted probability when one input is replaced with
  values from reference applicants).
- One-hot columns are summed back to their source feature, so explanations talk about "credit history", not "credit_history_Poor".
- **Global view:** mean absolute SHAP per feature, plus permutation importance on the test set.
- **Plain-language text** is assembled from the actual contributions and input values (top factors raising and lowering risk).
  No text is hard-coded or invented.

## Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Beginner-friendly Windows instructions are in [`setup_guide.txt`](setup_guide.txt).

## Run the application

```bash
streamlit run app.py
```

Open http://localhost:8501. If `models/credilens_model.joblib` is missing or incompatible, the demo model trains automatically on first load (a few seconds).

## Train the model

```bash
python train_model.py                                   # synthetic demo data
python train_model.py --data data/sample_credit_data.csv
python train_model.py --data my.csv --target status --positive bad
```

The script prints the model comparison and held-out metrics and saves `models/credilens_model.joblib`.

## Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The suite covers preprocessing, prediction, model selection, model loading, explanation additivity, dataset validation and headless runs of every page.

## Deploy (Streamlit Community Cloud)

1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io, choose **Create app**, pick the repository and branch, and set **Main file path** to `app.py`.
3. Under **Advanced settings** choose Python 3.11 (3.10-3.12 work).
4. Deploy. No secrets are required. If you later add credentials, put them in the app's **Secrets** settings (never commit `.streamlit/secrets.toml`).

## Screenshots

Add your own screenshots to `assets/screenshots/` (for example `landing.png`, `assessment.png`, `insights.png`) and embed them here:

```markdown
![Landing page](assets/screenshots/landing.png)
```

## Limitations

- The bundled model learns from synthetic data; do not interpret its metrics or scores as real-world credit risk.
- Predictions are probabilities from historical patterns, not guarantees about an individual.
- Models can encode bias present in the data. No fairness audit is included; run one before any real use.
- The saved model is a pickle tied to a scikit-learn version (the app retrains if versions differ).
- Assessment history is per browser session; uploaded data and uploaded-data models are not stored on disk.
- Loan repayment burden ignores interest (instalment = amount ÷ months), a simplification.

## Future improvements

- Probability calibration and calibration curves
- Fairness metrics across demographic groups
- Counterfactual "what would change this result" suggestions
- Persistent, privacy-preserving history and user accounts
- Support for additional public datasets with column mapping

## Credits

Made by Akhankhya and Team
