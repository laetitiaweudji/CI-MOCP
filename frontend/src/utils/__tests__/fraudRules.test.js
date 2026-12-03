import { describe, expect, it } from "vitest";

import { RULE_STATUS, evaluateFraudRules } from "../fraudRules";

const byId = (result, id) => result.rules.find((r) => r.id === id);

const cleanClaim = {
  claim: { Claim_ID: "C1", Claim_Amount: "45000.00", Claim_Date: "2026-11-28" },
  policy: { Policy_Start_Date: "2026-01-01", IDV: "680000.00" },
  vehicle: { Previous_Claim_Count: 0 },
  accidents: [{ Accident_Date: "2026-11-28" }],
  documents: [{ Document_Type: "RC" }, { Document_Type: "Driving Licence" }, { Document_Type: "Insurance Policy" }],
  repair_estimates: [{ Repair_Estimate: "45000.00" }],
  vehicle_damage: [{ Estimated_Damage_Cost: "15000.00" }, { Estimated_Damage_Cost: "30000.00" }],
};

const cleanChecks = {
  consistency: {
    deterministic: { registration: { outcome: "VERIFIED" }, policy: { outcome: "VERIFIED" } },
    accident_details: { accident_date: { outcome: "VERIFIED" }, fir_number: { outcome: "VERIFIED" } },
    validity: { policy_cover: { outcome: "VERIFIED" }, rc_validity: { outcome: "VERIFIED" }, licence_validity: { outcome: "VERIFIED" } },
  },
  duplication: { results: [{ status: "NO_MATCH_FOUND" }] },
};

describe("evaluateFraudRules", () => {
  it("flags nothing for a clean, consistent claim", () => {
    const result = evaluateFraudRules(cleanClaim, cleanChecks);
    expect(result.flagged).toBe(0);
    expect(result.checked).toBe(result.total);
    expect(result.priority).toBe("Low");
  });

  it("flags an early claim, an excessive amount, mismatches and reused photos", () => {
    const data = {
      ...cleanClaim,
      claim: { ...cleanClaim.claim, Claim_Amount: "900000.00" },
      accidents: [{ Accident_Date: "2026-01-10" }],
      documents: [{ Document_Type: "RC" }],
    };
    const checks = {
      consistency: {
        ...cleanChecks.consistency,
        deterministic: { registration: { outcome: "MISMATCH" }, policy: { outcome: "VERIFIED" } },
      },
      duplication: { results: [{ status: "EXACT_DUPLICATE" }] },
    };
    const result = evaluateFraudRules(data, checks);
    expect(byId(result, "early_claim").status).toBe(RULE_STATUS.FLAGGED);
    expect(byId(result, "amount_vs_idv").status).toBe(RULE_STATUS.FLAGGED);
    expect(byId(result, "amount_vs_estimate").status).toBe(RULE_STATUS.FLAGGED);
    expect(byId(result, "missing_documents").explanation).toContain("Driving Licence");
    expect(byId(result, "identifier_mismatch").status).toBe(RULE_STATUS.FLAGGED);
    expect(byId(result, "evidence_reuse").status).toBe(RULE_STATUS.FLAGGED);
    expect(result.priority).toBe("High");
  });

  it("reports 'could not check' instead of guessing when data or checks are missing", () => {
    const result = evaluateFraudRules({ claim: { Claim_ID: "C1" } });
    expect(byId(result, "early_claim").status).toBe(RULE_STATUS.NOT_CHECKED);
    expect(byId(result, "identifier_mismatch").status).toBe(RULE_STATUS.NOT_CHECKED);
    expect(byId(result, "evidence_reuse").status).toBe(RULE_STATUS.NOT_CHECKED);
    expect(byId(result, "missing_documents").status).toBe(RULE_STATUS.FLAGGED);
  });
});
