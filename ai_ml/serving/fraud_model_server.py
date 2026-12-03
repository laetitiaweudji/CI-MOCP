"""Local AI fraud-model service (demo prototype).

Loads the Random Forest trained by `ai_ml.experiments.run_fraud_experiment`
(ai_ml/model_artifacts/random_forest_fraud_label.pkl) and scores ONE live
claim sent by the backend, with SHAP explanations.

Run from the repo root with the ai_ml environment:
    ai_ml\\venv\\Scripts\\python.exe -m ai_ml.serving.fraud_model_server

Listens on 127.0.0.1:8001 only. Read-only: it never touches the database
and never saves anything. Uses ai_ml/model_artifacts/extended/ (trained on the
extended synthetic dataset) when present, else the original 654-claim model.
Either way the data is synthetic, so the score is a screening signal, not a
fraud verdict.
"""

from __future__ import annotations

import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from ai_ml.common import preprocessing
from ai_ml.common.feature_builder import TABLE_PREFIXES
from ai_ml.explainability.reason_codes import describe_reason_code, reason_code_for_feature
from ai_ml.explainability.shap_explainer import risk_level_from_probability

_AI_ML_DIR = Path(__file__).resolve().parents[1]
_ORIGINAL_DIR = _AI_ML_DIR / "model_artifacts"
_EXTENDED_DIR = _AI_ML_DIR / "model_artifacts" / "extended"
_EXTENDED_SETTINGS = _AI_ML_DIR / "datasets" / "CI_MICOP_15_Tables_Extended" / "generation_settings.json"
# Prefer the model trained on the extended dataset (original 654 claims +
# generated claims, see ai_ml/data_generation/generate_extended_claims.py)
# when it exists; otherwise fall back to the original model. FRAUD_MODEL_ARTIFACT_DIR overrides both.
if os.getenv("FRAUD_MODEL_ARTIFACT_DIR"):
    ARTIFACT_DIR = Path(os.environ["FRAUD_MODEL_ARTIFACT_DIR"])
elif (_EXTENDED_DIR / "random_forest_fraud_label.pkl").exists():
    ARTIFACT_DIR = _EXTENDED_DIR
else:
    ARTIFACT_DIR = _ORIGINAL_DIR
MODEL_PATH = ARTIFACT_DIR / "random_forest_fraud_label.pkl"

if ARTIFACT_DIR == _EXTENDED_DIR:
    try:
        _new = json.loads(_EXTENDED_SETTINGS.read_text())["new_claims"]
        TRAINING_DATA = (f"CI-MICOP synthetic dataset ({654 + _new:,} claims: 654 original + {_new:,} generated, "
                         "customer-grouped train/test split)")
    except Exception:
        TRAINING_DATA = "CI-MICOP extended synthetic dataset (customer-grouped train/test split)"
else:
    TRAINING_DATA = "CI-MICOP synthetic dataset (654 claims, customer-grouped train/test split)"
EVALUATION_PATH = ARTIFACT_DIR / "evaluation_results.json"
HOST = "127.0.0.1"
PORT = int(os.getenv("FRAUD_MODEL_PORT", "8001"))

PIPELINE = joblib.load(MODEL_PATH)
PREPROCESSOR = PIPELINE.named_steps["preprocess"]
CLASSIFIER = PIPELINE.named_steps["classifier"]
EXPLAINER = shap.TreeExplainer(CLASSIFIER)
NUMERIC_COLS = list(PREPROCESSOR.transformers_[0][2])
CATEGORICAL_COLS = list(PREPROCESSOR.transformers_[1][2])
MODEL_COLS = NUMERIC_COLS + CATEGORICAL_COLS
_ENCODER = PREPROCESSOR.named_transformers_["categorical"].named_steps["onehot"]
CATEGORIES = {col: list(cats) for col, cats in zip(CATEGORICAL_COLS, _ENCODER.categories_)}
FEATURE_NAMES = list(PREPROCESSOR.get_feature_names_out())

try:
    _metrics = json.loads(EVALUATION_PATH.read_text())["random_forest_0.5"]
    TEST_METRICS = {"pr_auc": _metrics["pr_auc"], "roc_auc": _metrics["roc_auc"], "n_test": _metrics["n_test"]}
except Exception:  # metrics are informational only
    TEST_METRICS = None

# Same table -> prefix mapping the training dataset used (feature_builder).
_SINGLE_ROW_TABLES = [
    "vehicles", "policies", "customers", "accidents", "vehicle_damage",
    "repair_estimates", "cross_document_consistency", "surveyor_inspections",
]
_PREFIX_LABEL = {
    "veh_": "Vehicle", "pol_": "Policy", "cust_": "Customer", "acc_": "Accident",
    "dmg_": "Damage", "est_": "Repair estimate", "cdc_": "Document consistency",
    "insp_": "Surveyor",
}
# The live app writes "Driving Licence"; the training dataset spelled it "Driving License".
_DOCUMENT_TYPE_ALIASES = {"Driving Licence": "Driving License"}


def _first(rows):
    return rows[0] if rows else None


def _build_feature_row(payload: dict) -> pd.DataFrame:
    """Rebuilds the training dataset's single claim-level row from the live tables."""
    claim = payload.get("claim") or {}
    row: dict = {k: v for k, v in claim.items()}

    for table in _SINGLE_ROW_TABLES:
        record = payload.get(table)
        if isinstance(record, list):
            record = _first(record)
        if not record:
            continue
        prefix = TABLE_PREFIXES[table]
        for key, value in record.items():
            row[f"{prefix}{key}"] = value

    documents = payload.get("documents") or []
    if documents:
        docs = pd.DataFrame(documents)
        docs["Claim_ID"] = claim.get("Claim_ID")
        docs["Document_Type"] = docs["Document_Type"].replace(_DOCUMENT_TYPE_ALIASES)
        for col in ("OCR_Confidence_Score", "Document_Completeness", "Document_Mismatch_Indicator"):
            docs[col] = pd.to_numeric(docs.get(col), errors="coerce")
        try:
            row.update(preprocessing.aggregate_documents(docs).iloc[0].to_dict())
        except Exception:
            pass

    evidence = payload.get("evidence") or []
    if evidence:
        ev = pd.DataFrame(evidence)
        ev["Claim_ID"] = claim.get("Claim_ID")
        for col in ("Image_Quality", "Vehicle_Damage_Detected", "Duplicate_Evidence_Indicator", "Evidence_Confidence_Score"):
            ev[col] = pd.to_numeric(ev.get(col), errors="coerce")
        try:
            row.update(preprocessing.aggregate_evidence(ev).iloc[0].to_dict())
        except Exception:
            pass

    # Engineered features, exactly as train_fraud_models.add_engineered_features.
    claim_amount = pd.to_numeric(row.get("Claim_Amount"), errors="coerce")
    estimate = pd.to_numeric(row.get("est_Repair_Estimate"), errors="coerce")
    row["repair_ratio"] = estimate / claim_amount if claim_amount and not pd.isna(claim_amount) else np.nan
    claim_date = pd.to_datetime(row.get("Claim_Date"), errors="coerce")
    start_date = pd.to_datetime(row.get("pol_Policy_Start_Date"), errors="coerce")
    row["days_since_policy_start"] = (claim_date - start_date).days if not (pd.isna(claim_date) or pd.isna(start_date)) else np.nan

    features: dict = {}
    for col in NUMERIC_COLS:
        value = row.get(col)
        if isinstance(value, bool):
            value = float(value)
        features[col] = pd.to_numeric(value, errors="coerce") if value is not None else np.nan
    for col in CATEGORICAL_COLS:
        value = row.get(col)
        cats = CATEGORIES[col]
        if isinstance(value, bool) and value not in cats:
            if "Y" in cats:
                value = "Y" if value else "N"
            elif "Yes" in cats:
                value = "Yes" if value else "No"
        features[col] = value if value is not None else np.nan

    frame = pd.DataFrame([features], columns=MODEL_COLS)
    frame[NUMERIC_COLS] = frame[NUMERIC_COLS].astype(float)
    frame[CATEGORICAL_COLS] = frame[CATEGORICAL_COLS].astype(object)
    return frame


def _raw_column_for(feature_name: str) -> tuple[str, str | None]:
    """'numeric__Claim_Amount' -> ('Claim_Amount', None);
    'categorical__Claim_Type_Theft' -> ('Claim_Type', 'Theft')."""
    kind, bare = feature_name.split("__", 1)
    if kind == "numeric":
        return bare, None
    best = max((c for c in CATEGORICAL_COLS if bare.startswith(c + "_")), key=len, default=bare)
    return best, bare[len(best) + 1:] if best != bare else None


def _label(raw_col: str) -> str:
    for prefix, label in _PREFIX_LABEL.items():
        if raw_col.startswith(prefix):
            return f"{label}: {raw_col[len(prefix):].replace('_', ' ')}"
    return raw_col.replace("_", " ").capitalize()


def _display(value) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def score(payload: dict) -> dict:
    X = _build_feature_row(payload)
    probability = float(PIPELINE.predict_proba(X)[0, 1])

    transformed = PREPROCESSOR.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    raw = EXPLAINER.shap_values(transformed)
    if isinstance(raw, list):
        values = raw[1][0]
    elif isinstance(raw, np.ndarray) and raw.ndim == 3:
        values = raw[0, :, 1]
    else:
        values = raw[0]

    factors = []
    for i in np.argsort(-values):
        if values[i] <= 0 or len(factors) >= 3:
            break
        raw_col, _category = _raw_column_for(FEATURE_NAMES[i])
        if any(f["feature"] == raw_col for f in factors):
            continue
        code = reason_code_for_feature(raw_col)
        value = _display(X.iloc[0][raw_col])
        factors.append({
            "feature": raw_col,
            "label": _label(raw_col),
            "value": value if value is not None else "not provided",
            "contribution": round(float(values[i]), 4),
            "reason_code": code,
            "reason": describe_reason_code(code),
        })

    present = int(X.iloc[0].notna().sum())
    return {
        "model": "Random Forest (scikit-learn)",
        "model_file": MODEL_PATH.name,
        "probability": round(probability, 4),
        "risk_level": risk_level_from_probability(probability),
        "top_factors": factors,
        "features_present": present,
        "features_total": len(MODEL_COLS),
        "training_data": TRAINING_DATA,
        "test_metrics": TEST_METRICS,
        "disclaimer": "Prototype model trained on synthetic data. A screening signal, not proof of fraud. "
                      "Final decision remains with the Claims Officer.",
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok", "model": MODEL_PATH.name, "artifact_dir": ARTIFACT_DIR.name,
                             "features": len(MODEL_COLS)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/score":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, score(payload))
        except Exception as exc:  # never crash the service on one bad claim
            self._send(500, {"error": f"scoring failed: {type(exc).__name__}"})

    def log_message(self, fmt, *args):
        print(f"[fraud-model] {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[fraud-model] Random Forest loaded ({len(MODEL_COLS)} features). Listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
