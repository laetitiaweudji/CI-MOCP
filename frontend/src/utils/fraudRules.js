// Rule-based fraud indicators for the Claims Officer's Fraud Risk tab.
//
// These are simple, explainable rules computed from this claim's live data
// and from the existing read-only checks (document consistency and evidence
// duplication). They are NOT a machine-learning model and NOT a fraud
// verdict: a "flagged" rule only means "look at this more closely". The
// final claim decision always stays with the Claims Officer.

export const RULE_STATUS = {
  FLAGGED: "FLAGGED",
  CLEAR: "CLEAR",
  NOT_CHECKED: "NOT_CHECKED",
};

// A claim filed within this many days of the policy start date is flagged.
export const EARLY_CLAIM_DAYS = 30;
// A claim amount above this multiple of an estimate is flagged.
export const AMOUNT_RATIO_LIMIT = 1.5;

const REQUIRED_DOCUMENT_TYPES = ["RC", "Driving Licence", "Insurance Policy"];

function toNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function toDate(value) {
  if (!value) return null;
  const date = new Date(`${String(value).slice(0, 10)}T00:00:00Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

function daysBetween(from, to) {
  return Math.round((to.getTime() - from.getTime()) / 86400000);
}

function inr(value) {
  return `Rs ${Math.round(value).toLocaleString("en-IN")}`;
}

function rule(id, label, status, explanation) {
  return { id, label, status, explanation };
}

function outcomeOf(finding) {
  return finding?.outcome ?? finding?.status ?? null;
}

function earlyClaimRule({ claim, policy, accidents }) {
  const label = "Claim soon after policy start";
  const accidentDate = toDate(accidents?.[0]?.Accident_Date ?? claim?.Claim_Date);
  const policyStart = toDate(policy?.Policy_Start_Date);
  if (!accidentDate || !policyStart) {
    return rule("early_claim", label, RULE_STATUS.NOT_CHECKED, "The accident date or the policy start date is not available.");
  }
  const days = daysBetween(policyStart, accidentDate);
  if (days >= 0 && days < EARLY_CLAIM_DAYS) {
    return rule("early_claim", label, RULE_STATUS.FLAGGED, `The accident happened ${days} day(s) after the policy started (less than ${EARLY_CLAIM_DAYS} days).`);
  }
  return rule("early_claim", label, RULE_STATUS.CLEAR, `The accident happened ${days} day(s) after the policy started.`);
}

function policyCoverRule({ consistency }) {
  const label = "Accident outside the policy period";
  const outcome = outcomeOf(consistency?.validity?.policy_cover);
  if (outcome === "INVALID_OR_EXPIRED") {
    return rule("policy_cover", label, RULE_STATUS.FLAGGED, "The policy was not in force on the accident date.");
  }
  if (outcome === "VERIFIED") {
    return rule("policy_cover", label, RULE_STATUS.CLEAR, "The policy was in force on the accident date.");
  }
  return rule("policy_cover", label, RULE_STATUS.NOT_CHECKED, "Policy cover on the accident date could not be checked.");
}

function amountVsInsuredValueRule({ claim, policy }) {
  const label = "Claim amount above insured value (IDV)";
  const amount = toNumber(claim?.Claim_Amount);
  const idv = toNumber(policy?.IDV) ?? toNumber(policy?.Sum_Insured);
  if (amount === null || idv === null || idv <= 0) {
    return rule("amount_vs_idv", label, RULE_STATUS.NOT_CHECKED, "The claim amount or the insured value is not available.");
  }
  if (amount > idv) {
    return rule("amount_vs_idv", label, RULE_STATUS.FLAGGED, `Claimed ${inr(amount)} is more than the insured value of ${inr(idv)}.`);
  }
  return rule("amount_vs_idv", label, RULE_STATUS.CLEAR, `Claimed ${inr(amount)} is within the insured value of ${inr(idv)}.`);
}

function amountVsEstimateRule({ claim, repair_estimates: estimates }) {
  const label = "Claim amount much higher than repair estimate";
  const amount = toNumber(claim?.Claim_Amount);
  const values = (estimates ?? []).map((e) => toNumber(e.Repair_Estimate)).filter((v) => v !== null && v > 0);
  if (amount === null || values.length === 0) {
    return rule("amount_vs_estimate", label, RULE_STATUS.NOT_CHECKED, "No repair estimate amount is recorded for this claim.");
  }
  const estimate = Math.max(...values);
  if (amount > estimate * AMOUNT_RATIO_LIMIT) {
    return rule("amount_vs_estimate", label, RULE_STATUS.FLAGGED, `Claimed ${inr(amount)} is more than ${AMOUNT_RATIO_LIMIT}x the repair estimate of ${inr(estimate)}.`);
  }
  return rule("amount_vs_estimate", label, RULE_STATUS.CLEAR, `Claimed ${inr(amount)} is in line with the repair estimate of ${inr(estimate)}.`);
}

function amountVsSurveyorRule({ claim, vehicle_damage: damages }) {
  const label = "Claim amount much higher than surveyor's damage cost";
  const amount = toNumber(claim?.Claim_Amount);
  const costs = (damages ?? []).map((d) => toNumber(d.Estimated_Damage_Cost)).filter((v) => v !== null);
  const total = costs.reduce((sum, value) => sum + value, 0);
  if (amount === null || costs.length === 0 || total <= 0) {
    return rule("amount_vs_surveyor", label, RULE_STATUS.NOT_CHECKED, "The surveyor has not recorded a damage cost yet.");
  }
  if (amount > total * AMOUNT_RATIO_LIMIT) {
    return rule("amount_vs_surveyor", label, RULE_STATUS.FLAGGED, `Claimed ${inr(amount)} is more than ${AMOUNT_RATIO_LIMIT}x the surveyor's total damage cost of ${inr(total)}.`);
  }
  return rule("amount_vs_surveyor", label, RULE_STATUS.CLEAR, `Claimed ${inr(amount)} is in line with the surveyor's total damage cost of ${inr(total)}.`);
}

function missingDocumentsRule({ documents }) {
  const label = "Required documents missing";
  const present = new Set((documents ?? []).map((d) => d.Document_Type));
  const missing = REQUIRED_DOCUMENT_TYPES.filter((type) => !present.has(type));
  if (missing.length > 0) {
    return rule("missing_documents", label, RULE_STATUS.FLAGGED, `Not submitted: ${missing.join(", ")}.`);
  }
  return rule("missing_documents", label, RULE_STATUS.CLEAR, "RC, Driving Licence and Insurance Policy are all submitted.");
}

function identifierMismatchRule({ consistency }) {
  const label = "Document numbers do not match records";
  const findings = consistency?.deterministic;
  if (!findings) {
    return rule("identifier_mismatch", label, RULE_STATUS.NOT_CHECKED, "The document consistency check did not run.");
  }
  const names = { registration: "registration number", policy: "policy number" };
  const outcomes = Object.entries(names).map(([key, name]) => [name, outcomeOf(findings[key])]);
  const mismatched = outcomes.filter(([, outcome]) => outcome === "MISMATCH").map(([name]) => name);
  if (mismatched.length > 0) {
    return rule("identifier_mismatch", label, RULE_STATUS.FLAGGED, `Mismatch with insurer records: ${mismatched.join(", ")}.`);
  }
  if (outcomes.some(([, outcome]) => outcome === "VERIFIED" || outcome === "MATCH")) {
    return rule("identifier_mismatch", label, RULE_STATUS.CLEAR, "Numbers read from the documents match the insurer's records.");
  }
  return rule("identifier_mismatch", label, RULE_STATUS.NOT_CHECKED, "The registration and policy numbers could not be read from the documents.");
}

function accidentDetailsRule({ consistency }) {
  const label = "Accident details do not match the FIR";
  const findings = consistency?.accident_details;
  if (!findings) {
    return rule("accident_details", label, RULE_STATUS.NOT_CHECKED, "The accident detail check did not run.");
  }
  const names = { accident_date: "accident date", accident_time: "accident time", fir_number: "FIR number" };
  const outcomes = Object.entries(names).map(([key, name]) => [name, outcomeOf(findings[key])]);
  const mismatched = outcomes.filter(([, outcome]) => outcome === "MISMATCH").map(([name]) => name);
  if (mismatched.length > 0) {
    return rule("accident_details", label, RULE_STATUS.FLAGGED, `Different from the FIR: ${mismatched.join(", ")}.`);
  }
  if (outcomes.some(([, outcome]) => outcome === "VERIFIED" || outcome === "MATCH")) {
    return rule("accident_details", label, RULE_STATUS.CLEAR, "The details given in the claim match the FIR.");
  }
  return rule("accident_details", label, RULE_STATUS.NOT_CHECKED, "No FIR details could be compared.");
}

function validityRule({ consistency }) {
  const label = "Invalid or expired documents";
  const findings = consistency?.validity;
  if (!findings) {
    return rule("validity", label, RULE_STATUS.NOT_CHECKED, "The validity check did not run.");
  }
  const names = { rc_validity: "RC", licence_validity: "driving licence", licence_class: "licence vehicle class" };
  const outcomes = Object.entries(names).map(([key, name]) => [name, outcomeOf(findings[key])]);
  const invalid = outcomes.filter(([, outcome]) => outcome === "INVALID_OR_EXPIRED").map(([name]) => name);
  if (invalid.length > 0) {
    return rule("validity", label, RULE_STATUS.FLAGGED, `Not valid on the accident date: ${invalid.join(", ")}.`);
  }
  if (outcomes.some(([, outcome]) => outcome === "VERIFIED")) {
    return rule("validity", label, RULE_STATUS.CLEAR, "The submitted RC and licence were valid on the accident date.");
  }
  return rule("validity", label, RULE_STATUS.NOT_CHECKED, "RC and licence validity could not be checked.");
}

function evidenceReuseRule({ duplication }) {
  const label = "Evidence photo reused";
  const results = duplication?.results;
  if (!results) {
    return rule("evidence_reuse", label, RULE_STATUS.NOT_CHECKED, "The photo duplication check did not run.");
  }
  const copies = results.filter((r) => r.status === "EXACT_DUPLICATE" || r.status === "NEAR_DUPLICATE");
  if (copies.length > 0) {
    return rule("evidence_reuse", label, RULE_STATUS.FLAGGED, `${copies.length} photo(s) match another stored photo.`);
  }
  if (results.some((r) => r.status === "NO_MATCH_FOUND")) {
    return rule("evidence_reuse", label, RULE_STATUS.CLEAR, "No copy of these photos was found among stored photos.");
  }
  return rule("evidence_reuse", label, RULE_STATUS.NOT_CHECKED, "No readable photos to compare.");
}

function previousClaimsRule({ vehicle }) {
  const label = "Previous claims on this vehicle";
  const count = toNumber(vehicle?.Previous_Claim_Count);
  if (count === null) {
    return rule("previous_claims", label, RULE_STATUS.NOT_CHECKED, "The vehicle's claim history is not available.");
  }
  if (count > 0) {
    return rule("previous_claims", label, RULE_STATUS.FLAGGED, `This vehicle has ${count} previous claim(s) on record.`);
  }
  return rule("previous_claims", label, RULE_STATUS.CLEAR, "No previous claims are recorded for this vehicle.");
}

/**
 * Runs every rule. `data` is the officer claim workspace (claim, policy,
 * vehicle, accidents, documents, repair_estimates, vehicle_damage);
 * `consistency` and `duplication` are the results of the existing check
 * endpoints, or null when they could not run.
 */
export function evaluateFraudRules(data, { consistency = null, duplication = null } = {}) {
  const input = { ...(data ?? {}), consistency, duplication };
  const rules = [
    earlyClaimRule(input),
    policyCoverRule(input),
    amountVsInsuredValueRule(input),
    amountVsEstimateRule(input),
    amountVsSurveyorRule(input),
    missingDocumentsRule(input),
    identifierMismatchRule(input),
    accidentDetailsRule(input),
    validityRule(input),
    evidenceReuseRule(input),
    previousClaimsRule(input),
  ];
  const flagged = rules.filter((r) => r.status === RULE_STATUS.FLAGGED).length;
  const checked = rules.filter((r) => r.status !== RULE_STATUS.NOT_CHECKED).length;
  const priority = flagged === 0 ? "Low" : flagged <= 2 ? "Medium" : "High";
  return { rules, flagged, checked, total: rules.length, priority };
}
