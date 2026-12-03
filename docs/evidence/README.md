# CI-MICOP — test and model evidence

Evidence for the CI-MICOP fraud model and test suites, collected on 3 December 2026.

## Files

| File | What it shows |
|---|---|
| `test_results.txt` | Backend tests: 1,045 passed, 2 skipped (expected), 0 failed. AI/ML tests: 101 passed, 0 failed. Includes the exact commands. |
| `model_metrics.json` | Test-set metrics for the rule baseline, Logistic Regression and Random Forest: ROC-AUC, PR-AUC, precision, recall, confusion matrices. Copied from `ai_ml/model_artifacts/extended/evaluation_results.json`. |
| `shap_feature_importance.png` | The 12 features with the largest mean absolute SHAP value for the served Random Forest, on its 535 test claims. |
| `confusion_matrix_random_forest.png` | Random Forest confusion matrix on the same test set, threshold 0.5. |

**Headline result (served model, Random Forest):** ROC-AUC 0.79, PR-AUC 0.49, precision 0.36, recall 0.59 on 535 test claims. Test customers never appear in training (customer-grouped split).

**Data caveat:** the model is trained on synthetic data. That is the original 654 claims plus 2,000 generated claims whose fraud clues agree across tables (`ai_ml/data_generation/generate_extended_claims.py`). The score is a screening signal, not proof of fraud, and the Claims Officer always makes the decision.

## Run the AI service

The dataset and model files are git-ignored. Rebuild them once from the repository root (Windows):

```bat
:: 1. Build the extended dataset (original 15 Excel tables must be in ai_ml\datasets\CI_MICOP_15_Tables_Complete)
ai_ml\venv\Scripts\python.exe -m ai_ml.data_generation.generate_extended_claims --n 2000 --seed 7

:: 2. Train into a separate folder (the original model files are left untouched)
set CI_MICOP_DATASET_DIR=%CD%\ai_ml\datasets\CI_MICOP_15_Tables_Extended
set CI_MICOP_ARTIFACT_DIR=%CD%\ai_ml\model_artifacts\extended
ai_ml\venv\Scripts\python.exe -m ai_ml.experiments.run_fraud_experiment

:: 3. Start the AI service (about a minute to load), listening on http://127.0.0.1:8001
ai_ml\venv\Scripts\python.exe -m ai_ml.serving.fraud_model_server
```

Check it is up: `curl http://127.0.0.1:8001/health` should return `"status": "ok"` and `"artifact_dir": "extended"`. If the extended model is missing, the service falls back to the original model in `ai_ml/model_artifacts/`.

## Score a claim

With the backend running (`cd backend` then `venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`):

**From the app:** log in as a Claims Officer, open a claim, go to the **Fraud Risk** tab and click **Run AI Model**.

**From the command line:**

```bash
# 1. Log in as an officer (development seed user) and copy the access_token from the reply
curl -X POST http://127.0.0.1:8000/api/v1/auth/login -d "username=dev_officer&password=<dev password>"

# 2. Score one claim
curl -X POST -H "Authorization: Bearer <access_token>" http://127.0.0.1:8000/api/v1/officer/claims/DEV-CLM-001/fraud-model/score
```

The reply holds `probability`, `risk_level`, `top_factors` (the three SHAP reasons), `test_metrics` and a disclaimer. Nothing is saved, and the claim's decision is never changed. If the AI service is not running, the reply is `"available": false` with a "not connected" message.
