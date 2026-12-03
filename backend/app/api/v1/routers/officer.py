from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.v1.deps import get_db, require_claims_officer_employee_id, require_roles
from app.crud import accident as crud_accident
from app.crud import authentication_user as crud_user
from app.crud import claim as crud_claim
from app.crud import claim_decision_audit as crud_audit
from app.crud import cross_document_consistency as crud_consistency
from app.crud import document as crud_document
from app.crud import evidence as crud_evidence
from app.crud import fraud_risk_analysis as crud_fraud
from app.crud import repair_estimate as crud_repair_estimate
from app.crud import surveyor_inspection as crud_inspection
from app.crud import vehicle_damage as crud_vehicle_damage
from app.db_models.authentication_user import AuthenticationUser
from app.schemas.claim import ClaimOut, ClaimSummaryOut
from app.schemas.claim_detail import (
    AccidentOut,
    ClaimDecisionAuditOut,
    CrossDocumentConsistencyOut,
    EvidenceOut,
    FraudRiskAnalysisOut,
    RepairEstimateOut,
    VehicleDamageOut,
)
from app.schemas.ai_analysis import AiClaimAnalysisOut
from app.schemas.ai_pipeline import LiveAiAnalysisRunOut
from app.schemas.document import DocumentOut
from app.schemas.document_analysis import ClaimDocumentAnalysisOut, DocumentAnalysisOut, DocumentCompletenessOut
from app.schemas.document_consistency import DocumentConsistencyOut, EntityConsistencyOut
from app.schemas.entity_extraction import EntityCandidateOut, EntityExtractionResultOut
from app.schemas.evidence_duplication import ClaimEvidenceDuplicationOut, EvidenceDuplicationOut, EvidenceMatchOut
from app.schemas.evidence_quality import ClaimPhotoQualityOut, PhotoMeasurementsOut, PhotoQualityOut
from app.schemas.officer import AssignSurveyorRequest, DecisionCreate, SurveyorSummaryOut
from app.schemas.repair_estimate_checks import (
    ClaimRepairEstimateChecksOut,
    EstimateCheckOut,
    EstimateResultOut,
    QuoteComparisonOut,
)
from app.schemas.semantic_consistency import (
    AccidentDetailsConsistencyOut,
    ClaimSemanticConsistencyOut,
    DocumentRefOut,
    DocumentValidityOut,
    SemanticConsistencyOut,
    ValidityCheckOut,
)
from app.schemas.surveyor import SurveyorInspectionOut
from app.services import (
    accident_consistency,
    ai_analysis,
    ai_pipeline,
    claim_decision,
    document_analysis,
    document_consistency,
    document_validity,
    entity_extraction,
    evidence_capture,
    evidence_duplication,
    evidence_quality,
    evidence_storage,
    fraud_model_client,
    repair_estimate_checks,
    semantic_consistency,
    surveyor_assignment,
)
from app.services.claim_access import get_claim_or_403

router = APIRouter(prefix="/officer", tags=["officer"])

_officer_or_admin = require_roles("Claims Officer", "Admin")


@router.get("/surveyors", response_model=list[SurveyorSummaryOut])
def list_eligible_surveyors(
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Active Surveyor accounts eligible for claim assignment."""
    return crud_user.list_active_surveyors(db)


@router.post(
    "/claims/{claim_id}/assign-surveyor",
    response_model=SurveyorInspectionOut,
    status_code=status.HTTP_201_CREATED,
)
def assign_surveyor(
    claim_id: str,
    payload: AssignSurveyorRequest,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Claims Officer/Admin assigns a Surveyor to a claim by creating the
    claim's first surveyor_inspections row - see
    services/surveyor_assignment.py for the full rule set."""
    return surveyor_assignment.assign_surveyor_to_claim(db, claim_id, payload.surveyor_employee_id)


@router.post(
    "/claims/{claim_id}/decision",
    response_model=ClaimDecisionAuditOut,
    status_code=status.HTTP_201_CREATED,
)
def submit_decision(
    claim_id: str,
    payload: DecisionCreate,
    employee_id: str = Depends(require_claims_officer_employee_id),
    db: Session = Depends(get_db),
):
    """Claims Officer records the claim's final decision. Admin is
    intentionally not permitted here - see
    api/v1/deps.py::require_claims_officer_employee_id for why. The
    decision is always the human officer's own selection - AI signals, if
    any genuinely exist, are carried forward as supporting information
    only (see services/claim_decision.py)."""
    return claim_decision.record_decision_for_officer(db, employee_id, claim_id, payload)


@router.get("/claims", response_model=list[ClaimSummaryOut])
def list_claims_for_processing(
    claim_status: str | None = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    return crud_claim.list_all(db, skip, limit, claim_status)


@router.get("/claims/{claim_id}")
def read_claim_processing_detail(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Aggregated claim-processing view: the claim plus accident details,
    documents, damage, repair estimates, surveyor findings, evidence,
    cross-document consistency, fraud risk, and prior decision audit
    history. Accidents and evidence are claim-scoped tables (Claim_ID is
    a NOT NULL FK on both - see db_models/accident.py, db_models/
    evidence.py); there is no role restriction on either in the database
    or in crud/accident.py, crud/evidence.py - only the Surveyor-specific
    /surveyor/claims/{id} endpoint happened to be the only place reading
    them until now. Each evidence item's capture metadata (location
    source/status, never a raw storage path) is attached the same way
    the dedicated .../evidence/locations endpoint already does, via
    evidence_capture.public_view - None when no verified capture record
    exists (e.g. a dataset-imported row), never fabricated."""
    claim = get_claim_or_403(db, claim_id, current_user)
    return {
        "claim": ClaimOut.model_validate(claim),
        "accidents": [AccidentOut.model_validate(a) for a in crud_accident.list_by_claim(db, claim_id)],
        "documents": [DocumentOut.model_validate(d) for d in crud_document.list_by_claim(db, claim_id)],
        "vehicle_damage": [
            VehicleDamageOut.model_validate(d) for d in crud_vehicle_damage.list_by_claim(db, claim_id)
        ],
        "repair_estimates": [
            RepairEstimateOut.model_validate(r) for r in crud_repair_estimate.list_by_claim(db, claim_id)
        ],
        "surveyor_inspections": [
            SurveyorInspectionOut.model_validate(i) for i in crud_inspection.list_by_claim(db, claim_id)
        ],
        "evidence": [
            {
                **EvidenceOut.model_validate(e).model_dump(),
                "capture": evidence_capture.public_view(evidence_capture.read_metadata(e)),
            }
            for e in crud_evidence.list_by_claim(db, claim_id)
        ],
        "cross_document_consistency": [
            CrossDocumentConsistencyOut.model_validate(c)
            for c in crud_consistency.list_by_claim(db, claim_id)
        ],
        "fraud_risk_analysis": [
            FraudRiskAnalysisOut.model_validate(r) for r in crud_fraud.list_by_claim(db, claim_id)
        ],
        "decision_audit": [
            ClaimDecisionAuditOut.model_validate(a) for a in crud_audit.list_by_claim(db, claim_id)
        ],
    }


@router.get("/claims/{claim_id}/evidence/{evidence_id}/image")
def read_claim_evidence_image(
    claim_id: str,
    evidence_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """One evidence photo on a claim the officer/admin may already read in
    full (get_claim_or_403 below). The evidence row is re-checked against
    this exact claim_id, so an evidence id from a different claim can
    never be substituted in the URL to leak it. Served from the
    server-derived storage path only (evidence_storage.storage_path_for
    sanitizes and root-checks it - no client-supplied path is ever used);
    answers 404 if the row, the claim link, or the file itself is
    missing, rather than fabricating an image. Read-only: never changes
    the evidence, claim, survey, or decision state."""
    get_claim_or_403(db, claim_id, current_user)
    not_found = HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    evidence = crud_evidence.get(db, evidence_id)
    if evidence is None or evidence.Claim_ID != claim_id:
        raise not_found
    try:
        path = evidence_storage.storage_path_for(evidence.Claim_ID, evidence.Evidence_ID, evidence.File_Name)
    except ValueError:
        raise not_found
    if not path.is_file():
        raise not_found
    metadata = evidence_capture.read_metadata(evidence)
    image_format = ((metadata or {}).get("server") or {}).get("image_format")
    if image_format is None:
        image_format = "PNG" if evidence.File_Name.lower().endswith(".png") else "JPEG"
    media_type = "image/png" if image_format == "PNG" else "image/jpeg"
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, no-store"})


@router.get("/claims/{claim_id}/ai-analysis", response_model=AiClaimAnalysisOut)
def read_ai_analysis(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Read-only aggregation of existing AI/ML artifacts for this claim -
    the Step 5.4 risk-fusion research prototype plus the fraud_risk_analysis/
    cross_document_consistency/repair_estimates tables. Computes nothing
    live and has no write path - see services/ai_analysis.py and
    docs/project_documentation/AI_BACKEND_INTEGRATION.md."""
    return ai_analysis.get_ai_analysis_for_claim(db, claim_id)


@router.post("/claims/{claim_id}/ai-analysis/run", response_model=LiveAiAnalysisRunOut)
def run_live_ai_analysis(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """On-demand live AI analysis for THIS claim's actual current data -
    the "NEW/LIVE CLAIM DATA -> AI processing -> AI result" pipeline that
    the read-only GET /ai-analysis endpoint (Step 5.8.10) does not
    provide. Analyze-only: has no write path, cannot touch
    Claim.Final_Decision/Approved_Amount, and its result is never
    persisted - see services/ai_pipeline.py and
    docs/project_documentation/LIVE_AI_PIPELINE.md."""
    return ai_pipeline.run_claim_ai_analysis(db, claim_id)


@router.post("/claims/{claim_id}/fraud-model/score")
def score_claim_with_fraud_model(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Scores THIS claim with the trained Random Forest fraud model served
    by the local AI service (ai_ml/serving/fraud_model_server.py).
    Analyze-only: nothing is persisted and the decision is never touched.
    Returns available=False when the AI service is not running."""
    claim = get_claim_or_403(db, claim_id, current_user)
    return fraud_model_client.score_claim(db, claim)


@router.post("/claims/{claim_id}/documents/analyze", response_model=ClaimDocumentAnalysisOut)
def analyze_claim_documents(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Step 5.8.12: OCRs every document currently on this claim and
    persists ONE claim-level document-completeness ratio onto each of
    those Document rows (the schema has no claim-level completeness
    column - see services/document_analysis.py and
    docs/project_documentation/DOCUMENT_COMPLETENESS_AND_OCR.md).
    Analysis-only: never touches Final_Decision, Approved_Amount, or
    claim_decision_audit, and never approves/rejects a claim."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")

    documents, results, completeness = document_analysis.analyze_claim_documents(db, claim)

    # Step 5.8.13-B: computed once for the whole claim - re-reads every
    # relevant document's already-persisted Extracted_Text (all just
    # written above), never re-runs OCR itself.
    consistency = document_consistency.compare_claim_documents(db, claim)

    def _consistency_out() -> DocumentConsistencyOut:
        return DocumentConsistencyOut(
            registration=EntityConsistencyOut(
                status=consistency.registration.status,
                structured_value=consistency.registration.structured_value,
                extracted_value=consistency.registration.extracted_value,
                matched_document_type=consistency.registration.matched_document_type,
                matched_document_id=consistency.registration.matched_document_id,
                explanation=consistency.registration.explanation,
                outcome=consistency.registration.outcome or None,
            ),
            policy=EntityConsistencyOut(
                status=consistency.policy.status,
                structured_value=consistency.policy.structured_value,
                extracted_value=consistency.policy.extracted_value,
                matched_document_type=consistency.policy.matched_document_type,
                matched_document_id=consistency.policy.matched_document_id,
                explanation=consistency.policy.explanation,
                outcome=consistency.policy.outcome or None,
            ),
        )

    def _entities_out(document, result) -> EntityExtractionResultOut:
        # Step 5.8.13-A: best-effort, deterministic, read-time-only - never
        # persisted, never compared against the claim's structured data.
        entities = entity_extraction.extract_entities(
            result.text, document_type=document.Document_Type, ocr_confidence=result.confidence
        )
        return EntityExtractionResultOut(
            status=entities.status,
            entities=[
                EntityCandidateOut(
                    entity_type=e.entity_type,
                    value=e.value,
                    normalized_value=e.normalized_value,
                    confidence=e.confidence,
                    source=e.source,
                    reason=e.reason,
                )
                for e in entities.entities
            ],
            limitations=entities.limitations,
        )

    return ClaimDocumentAnalysisOut(
        Claim_ID=claim_id,
        documents_analyzed=len(documents),
        documents=[
            DocumentAnalysisOut(
                Document_ID=document.Document_ID,
                Document_Type=document.Document_Type,
                extraction_status=result.status,
                extracted_text=result.text,
                ocr_confidence=result.confidence,
                mismatch_indicator=document.Document_Mismatch_Indicator,
                completeness=DocumentCompletenessOut(
                    available=completeness.available,
                    required_document_types=completeness.required,
                    present_document_types=completeness.present,
                    missing_document_types=completeness.missing,
                    completeness_ratio=completeness.ratio,
                    explanation=completeness.explanation,
                ),
                entities=_entities_out(document, result),
                consistency=_consistency_out(),
                limitations=result.limitations,
            )
            for document, result in zip(documents, results)
        ],
        completeness=DocumentCompletenessOut(
            available=completeness.available,
            required_document_types=completeness.required,
            present_document_types=completeness.present,
            missing_document_types=completeness.missing,
            completeness_ratio=completeness.ratio,
            explanation=completeness.explanation,
        ),
        consistency=_consistency_out(),
    )


@router.post("/claims/{claim_id}/documents/semantic-consistency", response_model=ClaimSemanticConsistencyOut)
def analyze_claim_semantic_consistency(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Step 5.8.13-C: read-only semantic narrative-consistency RESEARCH
    PROTOTYPE - compares this claim's FIR and Survey Report narrative text
    for a stated-location agreement/disagreement signal only (see
    services/semantic_consistency.py and
    docs/project_documentation/SEMANTIC_DOCUMENT_CONSISTENCY.md). This is
    NOT fraud detection, NOT a risk score, and is NOT wired into
    ai_pipeline.py - an investigative signal for a Claims Officer only.
    The existing Step 5.8.13-B deterministic registration/policy result is
    returned alongside it, UNCHANGED and un-merged, so neither dimension
    can silently override the other. Step 5.8.16 adds `accident_details`
    (accident date and FIR number vs the accident record - see
    services/accident_consistency.py), also returned separately and
    un-merged. Analysis-only: never touches Final_Decision, Approved_Amount,
    or claim_decision_audit, and never approves/rejects a claim."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")

    narrative = semantic_consistency.compare_claim_narrative(db, claim)
    deterministic = document_consistency.compare_claim_documents(db, claim)
    accident = accident_consistency.compare_claim_accident_details(db, claim)
    validity = document_validity.check_claim_validity(db, claim)

    def _validity_out(check):
        return ValidityCheckOut(outcome=check.outcome, explanation=check.explanation,
                                evidence=check.evidence, limitations=check.limitations)

    def _ref_out(ref):
        if ref is None:
            return None
        return DocumentRefOut(document_id=ref.document_id, document_type=ref.document_type)

    def _entity_out(result):
        return EntityConsistencyOut(
            status=result.status,
            structured_value=result.structured_value,
            extracted_value=result.extracted_value,
            matched_document_type=result.matched_document_type,
            matched_document_id=result.matched_document_id,
            explanation=result.explanation,
            outcome=result.outcome or None,
        )

    return ClaimSemanticConsistencyOut(
        Claim_ID=claim_id,
        narrative=SemanticConsistencyOut(
            document_a=_ref_out(narrative.document_a),
            document_b=_ref_out(narrative.document_b),
            relationship=narrative.relationship,
            confidence=narrative.confidence,
            explanation=narrative.explanation,
            limitations=narrative.limitations,
        ),
        deterministic=DocumentConsistencyOut(
            registration=EntityConsistencyOut(
                status=deterministic.registration.status,
                structured_value=deterministic.registration.structured_value,
                extracted_value=deterministic.registration.extracted_value,
                matched_document_type=deterministic.registration.matched_document_type,
                matched_document_id=deterministic.registration.matched_document_id,
                explanation=deterministic.registration.explanation,
                outcome=deterministic.registration.outcome or None,
            ),
            policy=EntityConsistencyOut(
                status=deterministic.policy.status,
                structured_value=deterministic.policy.structured_value,
                extracted_value=deterministic.policy.extracted_value,
                matched_document_type=deterministic.policy.matched_document_type,
                matched_document_id=deterministic.policy.matched_document_id,
                explanation=deterministic.policy.explanation,
                outcome=deterministic.policy.outcome or None,
            ),
        ),
        accident_details=AccidentDetailsConsistencyOut(
            accident_date=_entity_out(accident.accident_date),
            fir_number=_entity_out(accident.fir_number),
            accident_time=_entity_out(accident.accident_time),
        ),
        validity=DocumentValidityOut(
            **{name: _validity_out(getattr(validity, name)) for name in DocumentValidityOut.model_fields}
        ),
    )


@router.post("/claims/{claim_id}/evidence/duplication-check", response_model=ClaimEvidenceDuplicationOut)
def check_claim_evidence_duplication(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Step 5.8.14: read-only evidence duplication / reuse check - compares
    each photo on this claim with every other stored evidence photo (this
    claim and other claims) using SHA-256 and a 64-bit difference hash (see
    services/evidence_duplication.py and
    docs/project_documentation/EVIDENCE_DUPLICATION.md). This is NOT fraud
    detection, NOT a risk score, and is NOT wired into ai_pipeline.py.
    Analysis-only: never writes Evidence.Duplicate_Evidence_Indicator,
    never touches Final_Decision, Approved_Amount, or claim_decision_audit."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")

    result = evidence_duplication.check_claim_evidence(db, claim)
    return ClaimEvidenceDuplicationOut(
        Claim_ID=claim_id,
        photos_checked=result.photos_checked,
        photos_compared_against=result.photos_compared_against,
        results=[
            EvidenceDuplicationOut(
                evidence_id=r.evidence_id,
                evidence_type=r.evidence_type,
                file_name=r.file_name,
                status=r.status,
                matches=[
                    EvidenceMatchOut(
                        evidence_id=m.evidence_id,
                        claim_id=m.claim_id,
                        same_claim=m.same_claim,
                        match_type=m.match_type,
                        hash_distance=m.hash_distance,
                    )
                    for m in r.matches
                ],
                explanation=r.explanation,
            )
            for r in result.results
        ],
        limitations=result.limitations,
    )


@router.post("/claims/{claim_id}/evidence/quality-check", response_model=ClaimPhotoQualityOut)
def check_claim_photo_quality(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Step 5.8.15: read-only evidence photo quality check - measures each
    photo on this claim for resolution, brightness, contrast and blur and
    reports plain flags (see services/evidence_quality.py and
    docs/project_documentation/EVIDENCE_PHOTO_QUALITY.md). NOT fraud
    detection, NOT a risk score, NOT wired into ai_pipeline.py.
    Analysis-only: never writes Evidence.Image_Quality, never touches
    Final_Decision, Approved_Amount, or claim_decision_audit."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")

    result = evidence_quality.check_claim_photo_quality(db, claim)
    return ClaimPhotoQualityOut(
        Claim_ID=claim_id,
        photos_checked=result.photos_checked,
        results=[
            PhotoQualityOut(
                evidence_id=r.evidence_id,
                evidence_type=r.evidence_type,
                file_name=r.file_name,
                status=r.status,
                flags=r.flags,
                measurements=(
                    PhotoMeasurementsOut(
                        width=r.measurements.width,
                        height=r.measurements.height,
                        brightness=r.measurements.brightness,
                        contrast=r.measurements.contrast,
                        reblur_ratio=r.measurements.reblur_ratio,
                    )
                    if r.measurements
                    else None
                ),
                explanation=r.explanation,
            )
            for r in result.results
        ],
        limitations=result.limitations,
    )


@router.get("/claims/{claim_id}/evidence/locations")
def read_claim_evidence_locations(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Read-only: every surveyor-camera evidence item's location source
    and status for this claim (services/evidence_capture.py
    claim_evidence_locations), so the Claims Officer can tell a
    GPS-verified location from an indoor-friendly map selection - never
    silently treated as equivalent. No storage path is ever returned."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")
    return {"Claim_ID": claim_id, "evidence": evidence_capture.claim_evidence_locations(db, claim_id)}


@router.post("/claims/{claim_id}/repair-estimates/check", response_model=ClaimRepairEstimateChecksOut)
def check_claim_repair_estimates(
    claim_id: str,
    current_user: AuthenticationUser = Depends(_officer_or_admin),
    db: Session = Depends(get_db),
):
    """Step 5.8.21: read-only repair estimate checks - sets each repair
    estimate on this claim against the claim's own amount, accident date and
    surveyor damage records, and puts multiple estimates side by side (see
    services/repair_estimate_checks.py and
    docs/project_documentation/REPAIR_ESTIMATE_CHECKS.md). NOT fraud
    detection, NOT a risk score, NOT wired into ai_pipeline.py.
    Analysis-only: never writes Excessive_Claim_Amount_Indicator or
    Estimate_Anomaly_Score, never touches Final_Decision, Approved_Amount, or
    claim_decision_audit."""
    claim = crud_claim.get(db, claim_id)
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")

    result = repair_estimate_checks.check_claim_repair_estimates(db, claim)
    quotes = result.quote_comparison
    return ClaimRepairEstimateChecksOut(
        Claim_ID=claim_id,
        estimates_checked=result.estimates_checked,
        results=[
            EstimateResultOut(
                estimate_id=r.estimate_id,
                garage_id=r.garage_id,
                estimate_date=r.estimate_date,
                repair_estimate=r.repair_estimate,
                status=r.status,
                checks=[
                    EstimateCheckOut(
                        check=c.check,
                        status=c.status,
                        value=c.value,
                        reference=c.reference,
                        explanation=c.explanation,
                    )
                    for c in r.checks
                ],
            )
            for r in result.results
        ],
        quote_comparison=(
            QuoteComparisonOut(
                estimates_compared=quotes.estimates_compared,
                garages=quotes.garages,
                lowest_estimate_id=quotes.lowest_estimate_id,
                lowest_amount=quotes.lowest_amount,
                highest_estimate_id=quotes.highest_estimate_id,
                highest_amount=quotes.highest_amount,
                difference=quotes.difference,
                difference_percent=quotes.difference_percent,
                explanation=quotes.explanation,
            )
            if quotes
            else None
        ),
        limitations=result.limitations,
    )
