import { Info, ListChecks } from "lucide-react";
import { useState } from "react";

import { checkClaimConsistency, checkEvidenceDuplication } from "../../services/officerService";
import { RULE_STATUS, evaluateFraudRules } from "../../utils/fraudRules";
import Button from "../common/Button";
import Card from "../common/Card";
import StatusBadge from "../common/StatusBadge";

const STATUS_LABEL = {
  [RULE_STATUS.FLAGGED]: "Flagged",
  [RULE_STATUS.CLEAR]: "Not flagged",
  [RULE_STATUS.NOT_CHECKED]: "Could not check",
};

const STATUS_TONE = {
  [RULE_STATUS.FLAGGED]: "warning",
  [RULE_STATUS.CLEAR]: "success",
  [RULE_STATUS.NOT_CHECKED]: "neutral",
};

const PRIORITY_TONE = { Low: "success", Medium: "warning", High: "danger" };

/**
 * Rule-based fraud indicators computed on demand from this claim's live
 * data and the existing read-only checks. Nothing runs on page load and
 * nothing is saved; nothing here calls the decision workflow.
 */
export default function RuleBasedFraudPanel({ data }) {
  const [state, setState] = useState({ status: "idle", result: null });

  async function handleRun() {
    setState({ status: "running", result: null });
    const claimId = data.claim.Claim_ID;
    const [consistency, duplication] = await Promise.allSettled([
      checkClaimConsistency(claimId),
      checkEvidenceDuplication(claimId),
    ]);
    const result = evaluateFraudRules(data, {
      consistency: consistency.status === "fulfilled" ? consistency.value : null,
      duplication: duplication.status === "fulfilled" ? duplication.value : null,
    });
    setState({ status: "done", result });
  }

  const { result } = state;

  return (
    <Card className="mb-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-ink">Rule-Based Fraud Indicators</h3>
          <p className="mt-1 text-sm text-muted">
            Explainable rules checked against this claim's live data, documents, photos and surveyor records.
          </p>
        </div>
        <Button onClick={handleRun} isLoading={state.status === "running"} disabled={state.status === "running"}>
          <ListChecks className="h-4 w-4" aria-hidden="true" />
          Run Fraud Rules
        </Button>
      </div>

      <p className="mt-4 flex items-center gap-2 rounded-card border border-brand-200 bg-brand-50 p-3 text-sm text-brand-800">
        <Info className="h-4 w-4 shrink-0" aria-hidden="true" />
        Rule-based indicators, not an AI model and not a fraud verdict. A flag means "look closer". Final claim
        decision remains with the Claims Officer.
      </p>

      {result && (
        <div className="mt-4 space-y-4 border-t border-border pt-4">
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <span className="text-ink">
              <span className="font-semibold">{result.flagged}</span> of {result.checked} checked rule(s) flagged
              {result.checked < result.total ? ` (${result.total - result.checked} could not be checked)` : ""}.
            </span>
            <span className="flex items-center gap-2">
              <span className="text-muted">Review priority:</span>
              <StatusBadge label={result.priority} tone={PRIORITY_TONE[result.priority]} />
            </span>
          </div>

          <ul className="grid grid-cols-1 gap-3 lg:grid-cols-2" aria-label="Fraud rules">
            {result.rules.map((item) => (
              <li key={item.id} className="rounded-card border border-border p-3 text-sm">
                <div className="flex items-center justify-between gap-3">
                  <span className="font-medium text-ink">{item.label}</span>
                  <StatusBadge label={STATUS_LABEL[item.status]} tone={STATUS_TONE[item.status]} />
                </div>
                <p className="mt-1 text-muted">{item.explanation}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}
