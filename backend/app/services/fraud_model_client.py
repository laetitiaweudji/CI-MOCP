"""Client for the local AI fraud-model service (ai_ml/serving/fraud_model_server.py).

Collects THIS claim's current rows from the database, sends them to the
model service, and returns its score. Read-only: nothing is written or
persisted, and the claim decision is never touched. If the service is not
running, a clear "not connected" result is returned instead of an error.
"""

from __future__ import annotations

import datetime as dt
import decimal
import os

import httpx
from sqlalchemy.orm import Session

from app.db_models.accident import Accident
from app.db_models.claim import Claim
from app.db_models.cross_document_consistency import CrossDocumentConsistency
from app.db_models.customer import Customer
from app.db_models.document import Document
from app.db_models.evidence import Evidence
from app.db_models.policy import Policy
from app.db_models.repair_estimate import RepairEstimate
from app.db_models.surveyor_inspection import SurveyorInspection
from app.db_models.vehicle import Vehicle
from app.db_models.vehicle_damage import VehicleDamage

SERVICE_URL = os.getenv("FRAUD_MODEL_SERVICE_URL", "http://127.0.0.1:8001")
NOT_CONNECTED = "AI fraud model service is not connected. Start it to see the model score."


def _value(v):
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    return v


def _row(obj) -> dict | None:
    if obj is None:
        return None
    return {c.key: _value(getattr(obj, c.key, None)) for c in obj.__table__.columns}


def _rows_for_claim(db: Session, model, claim_id: str) -> list[dict]:
    return [_row(r) for r in db.query(model).filter(model.Claim_ID == claim_id).all()]


# The app stores 0 in these score columns to mean "not measured yet" (set on
# upload / assignment and filled in later by analysis or the surveyor). The
# model must see that as unknown, not as a real, very low score - a real 0
# looks like a strong fraud clue to it.
_NOT_MEASURED_WHEN_ZERO = {
    "documents": ("Document_Completeness", "OCR_Confidence_Score"),
    "evidence": ("Evidence_Confidence_Score", "Image_Quality"),
    "repair_estimates": ("Estimate_Anomaly_Score",),
    "surveyor_inspections": ("Surveyor_Confidence_Score",),
}


def _blank_unmeasured(payload: dict) -> None:
    for table, fields in _NOT_MEASURED_WHEN_ZERO.items():
        for row in payload.get(table) or []:
            for field in fields:
                if row.get(field) == 0:
                    row[field] = None
            # Confidence only exists once the surveyor has submitted the report.
            if table == "surveyor_inspections" and not row.get("Survey_Report_Submitted"):
                row["Surveyor_Confidence_Score"] = None


def build_payload(db: Session, claim: Claim) -> dict:
    payload = {
        "claim": _row(claim),
        "vehicles": _row(db.get(Vehicle, claim.Vehicle_ID)),
        "policies": _row(db.get(Policy, claim.Policy_ID)),
        "customers": _row(db.get(Customer, claim.Customer_ID)),
    }
    for name, model in (
        ("accidents", Accident),
        ("vehicle_damage", VehicleDamage),
        ("repair_estimates", RepairEstimate),
        ("cross_document_consistency", CrossDocumentConsistency),
        ("surveyor_inspections", SurveyorInspection),
        ("documents", Document),
        ("evidence", Evidence),
    ):
        payload[name] = _rows_for_claim(db, model, claim.Claim_ID)
    _blank_unmeasured(payload)
    return payload


def score_claim(db: Session, claim: Claim) -> dict:
    try:
        payload = build_payload(db, claim)
        response = httpx.post(f"{SERVICE_URL}/score", json=payload, timeout=30.0)
    except httpx.HTTPError:
        return {"available": False, "message": NOT_CONNECTED}
    if response.status_code != 200:
        return {"available": False, "message": "The AI fraud model could not score this claim."}
    return {"available": True, "claim_id": claim.Claim_ID, **response.json()}
