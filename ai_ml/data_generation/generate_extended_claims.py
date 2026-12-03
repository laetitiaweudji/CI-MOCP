"""Builds an EXTENDED synthetic CI-MICOP dataset: the original 15 tables
plus N new claims whose fraud clues are consistent across tables.

Why: in the original export the fraud label is unrelated to every column a
model may use (all correlations ~0), and even the fraud table's own flags
disagree with their source tables (e.g. Evidence_Reuse_Indicator vs the
evidence table's duplicate flags). A model cannot learn from that.

How each new claim is made:
  1. Copy a random ORIGINAL claim (and its rows in every table) as a
     template, so all columns keep realistic values and formats.
  2. Draw the label: fraud with probability FRAUD_RATE.
  3. Draw each fraud clue with a probability that depends on the label
     (CLUE_RATES). Clues are never certain for fraud and do happen for
     honest claims, so no single rule gives the answer.
  4. Write each clue into the tables where it would really show up
     (dates, amounts, evidence rows, documents, consistency checks...).
  5. Derive the fraud_risk_analysis flags FROM those tables, so the
     tables agree with each other.

The original folder is never modified. Output goes to a new folder.

Run from the repo root:
    ai_ml\\venv\\Scripts\\python.exe -m ai_ml.data_generation.generate_extended_claims
    ai_ml\\venv\\Scripts\\python.exe -m ai_ml.data_generation.generate_extended_claims --n 2000 --seed 7
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ai_ml.common.data_loader import TABLE_FILES

AI_ML_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = AI_ML_DIR / "datasets" / "CI_MICOP_15_Tables_Complete"
OUTPUT_DIR = AI_ML_DIR / "datasets" / "CI_MICOP_15_Tables_Extended"

FRAUD_RATE = 0.15
FIRST_NEW_NUMBER = 100001  # new IDs look like CLM-100001, clearly apart from the originals

# clue -> (probability if fraud, probability if honest)
CLUE_RATES = {
    "early_claim": (0.35, 0.08),         # claim within 30 days of policy start
    "inflated_amount": (0.35, 0.07),     # claim amount 1.5-2.5x the repair estimate
    "evidence_reuse": (0.30, 0.05),      # a photo already used elsewhere
    "document_mismatch": (0.35, 0.10),   # documents disagree with each other
    "damage_mismatch": (0.30, 0.08),     # damage/photos don't match the story
    "low_surveyor_confidence": (0.35, 0.10),
    "missing_documents": (0.30, 0.10),
    "no_police_report": (0.55, 0.30),
    "prior_claims": (0.35, 0.15),        # customer has previous claims
    "suspicious_garage": (0.30, 0.05),   # garage ID is not a model feature (too many levels)
}
SUSPICIOUS_GARAGES = ["GAR-0007", "GAR-0019", "GAR-0042", "GAR-0063", "GAR-0081", "GAR-0094"]
OPTIONAL_DOCUMENT_TYPES = ["FIR", "RC", "Driving License", "Garage Bill"]
MATCH_FIELDS = [
    "Customer_Statement_Match", "FIR_Match", "Surveyor_Report_Match", "Repair_Estimate_Match",
    "Accident_Date_Match", "Accident_Location_Match", "Vehicle_Details_Match",
    "Damage_Description_Match", "Claim_Amount_Match",
]
MATCH_VALUE = {"Match": 1.0, "Partial Match": 0.6, "Mismatch": 0.2}


def _date(value: dt.date) -> str:
    return value.isoformat()


def _load_raw() -> dict[str, pd.DataFrame]:
    # Read without date parsing so dates stay in the files' own text format.
    return {name: pd.read_excel(SOURCE_DIR / file) for name, file in TABLE_FILES.items()}


class Generator:
    def __init__(self, raw: dict[str, pd.DataFrame], seed: int):
        self.raw = raw
        self.rng = np.random.default_rng(seed)
        self.by_claim = {
            name: {cid: grp for cid, grp in raw[name].groupby("Claim_ID")}
            for name in ["accidents", "vehicle_damage", "repair_estimates", "cross_document_consistency",
                         "claim_decision_audit", "tp_claims", "documents", "evidence"]
        }
        self.customers = raw["customers"].set_index("Customer_ID")
        self.vehicles = raw["vehicles"].set_index("Vehicle_ID")
        self.policies = raw["policies"].set_index("Policy_ID")
        self.out: dict[str, list[dict]] = {name: [] for name in TABLE_FILES}
        self.new_customers: list[str] = []
        self.label_counts = {0: 0, 1: 0}

    # ---------- small helpers ----------
    def u(self, lo: float, hi: float) -> float:
        return float(self.rng.uniform(lo, hi))

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def one_row(self, table: str, claim_id: str) -> dict | None:
        grp = self.by_claim[table].get(claim_id)
        return None if grp is None else grp.iloc[0].to_dict()

    # ---------- one claim ----------
    def make_claim(self, i: int) -> None:
        n = FIRST_NEW_NUMBER + i
        claim_id, policy_id, vehicle_id = f"CLM-{n}", f"POL-{n}", f"VEH-{n}"
        template = self.raw["claims"].iloc[int(self.rng.integers(len(self.raw["claims"])))].to_dict()
        t_id = template["Claim_ID"]

        fraud = self.chance(FRAUD_RATE)
        self.label_counts[int(fraud)] += 1
        clue = {name: self.chance(rates[0] if fraud else rates[1]) for name, rates in CLUE_RATES.items()}

        # --- customer (about 1 in 5 new claims reuses an earlier new customer) ---
        if self.new_customers and self.chance(0.2):
            customer_id = self.pick(self.new_customers)
        else:
            customer_id = f"CUST-{n}"
            self.new_customers.append(customer_id)
            cust = self.customers.loc[template["Customer_ID"]].to_dict()
            cust["Customer_ID"] = customer_id
            cust["Previous_Claim_Count"] = int(self.rng.integers(1, 3)) if clue["prior_claims"] else 0
            self.out["customers"].append(cust)
            self.out["authentication_users"].append({
                **self.raw["authentication_users"].iloc[0].to_dict(),
                "User_ID": f"USER-{n}", "Username": f"cust_{customer_id}", "Role": "Customer",
                "Customer_ID": customer_id, "Employee_ID": np.nan,
                "Email": f"customer{n}@example.org", "Phone": 9000000000 + n,
            })
        prior_claims = 1 if clue["prior_claims"] else 0

        # --- dates ---
        policy_start = dt.date(2025, 1, 1) + dt.timedelta(days=int(self.rng.integers(0, 545)))
        days_after = int(self.rng.integers(1, 31)) if clue["early_claim"] else int(self.rng.integers(31, 331))
        claim_date = policy_start + dt.timedelta(days=days_after)
        intimation = claim_date - dt.timedelta(days=int(self.rng.integers(0, 4)))
        accident_date = intimation - dt.timedelta(days=int(self.rng.integers(0, 6)))
        accident_date = max(accident_date, policy_start)
        decision_date = claim_date + dt.timedelta(days=int(self.rng.integers(15, 61)))

        # --- vehicle + policy ---
        veh = self.vehicles.loc[template["Vehicle_ID"]].to_dict()
        veh.update({
            "Vehicle_ID": vehicle_id, "Customer_ID": customer_id, "Policy_ID": policy_id,
            "Registration_Number": f"REG-{n}", "Chassis_Number": f"CHS{n}", "Engine_Number": f"ENG{n}",
            "Vehicle_Value": int(veh["Vehicle_Value"] * self.u(0.85, 1.15)),
            "Previous_Claim_Count": prior_claims,
            "Policy_Start_Date": _date(policy_start),
            "Policy_End_Date": _date(policy_start + dt.timedelta(days=365)),
        })
        self.out["vehicles"].append(veh)
        pol = self.policies.loc[template["Policy_ID"]].to_dict()
        pol.update({
            "Policy_ID": policy_id, "Customer_ID": customer_id, "Vehicle_ID": vehicle_id,
            "Policy_Number": policy_id, "Policy_Start_Date": _date(policy_start),
            "Policy_End_Date": _date(policy_start + dt.timedelta(days=365)),
        })
        self.out["policies"].append(pol)

        # --- amounts ---
        t_est = self.one_row("repair_estimates", t_id)
        estimate = int((t_est["Repair_Estimate"] if t_est else 60000) * self.u(0.8, 1.2))
        if clue["inflated_amount"]:
            claim_amount = int(estimate * self.u(1.5, 2.5))
        else:
            claim_amount = int(estimate * self.u(0.92, 1.15))

        # --- claim ---
        if fraud:
            decision = self.pick(["Rejected", "Rejected", "Partially Approved", "Approved"])
        else:
            decision = self.pick(["Approved", "Approved", "Approved", "Partially Approved", "Rejected"])
        approved = 0 if decision == "Rejected" else int(min(claim_amount, estimate) * (0.7 if decision == "Partially Approved" else 1.0))
        status = {"Rejected": "Rejected", "Partially Approved": "Partially Approved", "Approved": "Approved"}[decision]
        claim = dict(template)
        claim.update({
            "Claim_ID": claim_id, "Policy_ID": policy_id, "Customer_ID": customer_id, "Vehicle_ID": vehicle_id,
            "Claim_Number": claim_id, "Claim_Date": _date(claim_date), "Claim_Amount": claim_amount,
            "Approved_Amount": approved, "Claim_Status": status, "Final_Decision": decision,
            "Claim_Intimation_Date": _date(intimation),
            "Date_of_Disbursement": _date(decision_date + dt.timedelta(days=5)),
            "Decision_Date": _date(decision_date),
            "Claim_Processing_Days": (decision_date - claim_date).days,
        })
        self.out["claims"].append(claim)

        # --- accident ---
        acc = self.one_row("accidents", t_id)
        police = not clue["no_police_report"]
        acc.update({
            "Accident_ID": f"ACC-{n}", "Claim_ID": claim_id, "Accident_Date": _date(accident_date),
            "Police_Report_Available": police,
            "FIR_Number": f"FIR{int(self.rng.integers(1000, 10000))}" if police else np.nan,
            "Witness_Available": self.chance(0.3 if fraud else 0.5),
        })
        self.out["accidents"].append(acc)

        # --- vehicle damage ---
        dmg = self.one_row("vehicle_damage", t_id)
        dmg.update({
            "Damage_ID": f"DMG-{n}", "Claim_ID": claim_id, "Vehicle_ID": vehicle_id,
            "Estimated_Damage_Cost": int(estimate * self.u(0.9, 1.1)),
            "Vehicle_Damage_Mismatch_Indicator": clue["damage_mismatch"],
            "Photo_Evidence_Available": not (clue["damage_mismatch"] and self.chance(0.4)),
        })
        self.out["vehicle_damage"].append(dmg)

        # --- repair estimate ---
        est = dict(t_est) if t_est else self.raw["repair_estimates"].iloc[0].to_dict()
        scale = estimate / max(est["Repair_Estimate"], 1)
        garages = self.raw["repair_estimates"]["Garage_ID"].unique().tolist()
        normal_garages = [g for g in garages if g not in SUSPICIOUS_GARAGES]
        est.update({
            "Estimate_ID": f"EST-{n}", "Claim_ID": claim_id, "Vehicle_ID": vehicle_id,
            "Garage_ID": self.pick(SUSPICIOUS_GARAGES) if clue["suspicious_garage"] else self.pick(normal_garages),
            "Estimate_Date": _date(claim_date + dt.timedelta(days=int(self.rng.integers(1, 8)))),
            "Repair_Estimate": estimate,
            "Repair_Cost": int(estimate * self.u(0.95, 1.1)),
            "Parts_Cost": int(est["Parts_Cost"] * scale),
            "Labour_Cost": int(est["Labour_Cost"] * scale),
            "Painting_Cost": int(est["Painting_Cost"] * scale),
            "Excessive_Claim_Amount_Indicator": claim_amount > 1.4 * estimate,
            "Estimate_Anomaly_Score": round(self.u(0.55, 1.0) if clue["inflated_amount"] else self.u(0.0, 0.6), 2),
        })
        self.out["repair_estimates"].append(est)

        # --- evidence (1-3 rows from the template claim) ---
        ev_rows = [r.to_dict() for _, r in self.by_claim["evidence"][t_id].iterrows()]
        reuse_row = int(self.rng.integers(len(ev_rows))) if clue["evidence_reuse"] else -1
        mismatch_row = int(self.rng.integers(len(ev_rows))) if clue["damage_mismatch"] else -1
        for k, ev in enumerate(ev_rows, start=1):
            reused, off_location = (k - 1) == reuse_row, (k - 1) == mismatch_row
            ev.update({
                "Evidence_ID": f"EVI-{n}-{k}", "Claim_ID": claim_id, "File_Name": f"img_{n}_{k}.jpg",
                "Evidence_Date": _date(claim_date + dt.timedelta(days=int(self.rng.integers(0, 10)))),
                "Duplicate_Evidence_Indicator": reused,
                "Location_Match": not off_location,
                "Evidence_Confidence_Score": round(self.u(0.4, 0.7) if (reused or off_location) else self.u(0.75, 0.99), 2),
                "Verification_Status": "Failed" if reused else ev["Verification_Status"],
            })
            self.out["evidence"].append(ev)

        # --- surveyor inspection (present for ~81% of claims, as in the original) ---
        has_inspection = self.chance(0.81)
        if has_inspection:
            insp = self.raw["surveyor_inspections"].iloc[int(self.rng.integers(len(self.raw["surveyor_inspections"])))].to_dict()
            insp.update({
                "Inspection_ID": f"INS-{n}", "Claim_ID": claim_id,
                "Inspection_Date": _date(claim_date + dt.timedelta(days=int(self.rng.integers(1, 10)))),
                "Inspection_Location": acc["Accident_Location"],
                "Surveyor_Confidence_Score": round(self.u(0.45, 0.68) if clue["low_surveyor_confidence"] else self.u(0.72, 0.98), 2),
            })
            self.out["surveyor_inspections"].append(insp)

        # --- documents (template claim's set, some dropped if documents are missing) ---
        doc_rows = [r.to_dict() for _, r in self.by_claim["documents"][t_id].iterrows()]
        drop_types = set()
        if not police:
            drop_types.add("FIR")
        if clue["missing_documents"]:
            drop_types.update(self.rng.choice(OPTIONAL_DOCUMENT_TYPES, size=int(self.rng.integers(1, 3)), replace=False))
        kept = [d for d in doc_rows if d["Document_Type"] not in drop_types] or doc_rows[:1]
        bad_docs = set()
        if clue["document_mismatch"]:
            bad_docs = set(self.rng.choice(len(kept), size=min(len(kept), int(self.rng.integers(1, 3))), replace=False).tolist())
        for k, doc in enumerate(kept, start=1):
            bad = (k - 1) in bad_docs
            doc.update({
                "Document_ID": f"DOC-{n}-{k}", "Claim_ID": claim_id,
                "Document_Submitted_Date": _date(claim_date + dt.timedelta(days=int(self.rng.integers(0, 10)))),
                "Document_Mismatch_Indicator": bad,
                "Verification_Status": "Failed" if bad else self.pick(["Verified", "Verified", "Pending"]),
                "Document_Completeness": round(self.u(0.5, 0.75) if clue["missing_documents"] else self.u(0.8, 1.0), 2),
            })
            self.out["documents"].append(doc)

        # --- cross-document consistency ---
        cdc = self.one_row("cross_document_consistency", t_id)
        matches = {f: self.rng.choice(["Match", "Partial Match", "Mismatch"], p=[0.85, 0.12, 0.03]) for f in MATCH_FIELDS}
        if clue["document_mismatch"]:
            for f in self.rng.choice(MATCH_FIELDS[:6], size=int(self.rng.integers(2, 4)), replace=False):
                matches[f] = self.pick(["Mismatch", "Mismatch", "Partial Match"])
        if clue["inflated_amount"]:
            matches["Claim_Amount_Match"] = self.pick(["Mismatch", "Partial Match"])
            matches["Repair_Estimate_Match"] = self.pick(["Mismatch", "Partial Match"])
        if clue["damage_mismatch"]:
            matches["Damage_Description_Match"] = "Mismatch"
            matches["Vehicle_Details_Match"] = self.pick(["Mismatch", "Partial Match"])
        score = float(np.clip(np.mean([MATCH_VALUE[str(v)] for v in matches.values()]) + self.rng.normal(0, 0.04), 0, 1))
        accident_mismatch = any(matches[f] == "Mismatch" for f in ["Accident_Date_Match", "Accident_Location_Match", "FIR_Match"])
        cdc.update({**{k: str(v) for k, v in matches.items()},
                    "Consistency_ID": f"CON-{n}", "Claim_ID": claim_id,
                    "Document_Consistency_Score": round(score, 2),
                    "Document_Mismatch_Indicator": clue["document_mismatch"],
                    "Accident_Details_Mismatch_Indicator": accident_mismatch,
                    "Vehicle_Damage_Mismatch_Indicator": clue["damage_mismatch"],
                    "Overall_Consistency_Status": "Match" if score >= 0.85 else "Partial Match" if score >= 0.65 else "Mismatch"})
        self.out["cross_document_consistency"].append(cdc)

        # --- fraud risk analysis: flags DERIVED from the tables above ---
        flags = {
            "Duplicate_Claim_Indicator": self.chance(0.03),
            "Previous_Similar_Claim": clue["prior_claims"],
            "Suspicious_Garage_Indicator": clue["suspicious_garage"],
            "Claim_Immediately_After_Policy_Indicator": days_after <= 30,
            "Excessive_Claim_Amount_Indicator": est["Excessive_Claim_Amount_Indicator"],
            "Document_Mismatch_Indicator": cdc["Document_Mismatch_Indicator"],
            "Vehicle_Damage_Mismatch_Indicator": clue["damage_mismatch"],
            "Accident_Details_Mismatch_Indicator": accident_mismatch,
            "Evidence_Reuse_Indicator": clue["evidence_reuse"],
        }
        raised = sum(bool(v) for v in flags.values())
        risk = int(np.clip(10 + 13 * raised + self.rng.normal(0, 8), 0, 100))
        overall = int(np.clip(0.8 * risk + self.rng.normal(0, 6), 0, 100))
        self.out["fraud_risk_analysis"].append({
            "Risk_ID": f"RISK-{n}", "Claim_ID": claim_id, **flags,
            "Fraud_Risk_Score": risk, "Anomaly_Score": round(self.u(0, 1) * (0.5 + 0.1 * raised), 2),
            "Overall_Risk_Score": overall,
            "Risk_Category": "Critical" if overall >= 75 else "High" if overall >= 50 else "Medium" if overall >= 25 else "Low",
            "Fraud_Label": int(fraud),
        })

        # --- decision audit (post-decision; never a model feature) ---
        aud = self.one_row("claim_decision_audit", t_id)
        aud.update({
            "Audit_ID": f"AUD-{n}", "Claim_ID": claim_id,
            "AI_Recommendation": "Investigate" if overall >= 50 else "Approve",
            "Final_Decision": decision, "Approved_Amount": approved, "Decision_Date": _date(decision_date),
        })
        self.out["claim_decision_audit"].append(aud)

        # --- third-party claim (only if the template had one) ---
        tp = self.one_row("tp_claims", t_id)
        if tp is not None:
            tp.update({"TP_Claim_ID": f"TPC-{n}", "Claim_ID": claim_id})
            self.out["tp_claims"].append(tp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2000, help="number of new claims (default 2000)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    raw = _load_raw()
    gen = Generator(raw, args.seed)
    for i in range(args.n):
        gen.make_claim(i)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, file in TABLE_FILES.items():
        new_rows = pd.DataFrame(gen.out[name], columns=raw[name].columns)
        combined = pd.concat([raw[name], new_rows], ignore_index=True)
        combined.to_excel(OUTPUT_DIR / file, index=False)
        print(f"{file:<40} original {len(raw[name]):>5}  + new {len(new_rows):>5}  = {len(combined):>5}")
    # Not read by the pipeline, copied so the folder is a complete set.
    shutil.copy(SOURCE_DIR / "01_authentication_users.xlsx", OUTPUT_DIR / "01_authentication_users.xlsx")

    settings = {
        "generated_on": dt.date.today().isoformat(),
        "new_claims": args.n, "seed": args.seed, "fraud_rate": FRAUD_RATE,
        "new_fraud_claims": gen.label_counts[1], "new_honest_claims": gen.label_counts[0],
        "clue_rates_fraud_vs_honest": CLUE_RATES,
        "note": "Synthetic data. Original 654 claims are included unchanged.",
    }
    (OUTPUT_DIR / "generation_settings.json").write_text(json.dumps(settings, indent=2))
    print(f"\nNew claims: {args.n} ({gen.label_counts[1]} fraud, {gen.label_counts[0]} honest)")
    print(f"Written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
