import { BrainCircuit, Info } from "lucide-react";
import { useState } from "react";

import { scoreClaimWithFraudModel } from "../../services/officerService";
import Button from "../common/Button";
import Card from "../common/Card";
import StatusBadge from "../common/StatusBadge";

const RISK_TONE = { MINIMAL: "success", LOW: "success", MEDIUM: "warning", HIGH: "danger" };
const RISK_LABEL = { MINIMAL: "Minimal", LOW: "Low", MEDIUM: "Medium", HIGH: "High" };

/**
 * Live score from the trained Random Forest fraud model (served by the
 * local AI service). Runs only when the officer clicks; nothing is saved
 * and the decision workflow is never called.
 */
export default function AiFraudModelPanel({ claimId }) {
  const [state, setState] = useState({ status: "idle", result: null });

  async function handleRun() {
    setState({ status: "running", result: null });
    try {
      const result = await scoreClaimWithFraudModel(claimId);
      setState({ status: "done", result });
    } catch {
      setState({ status: "done", result: { available: false, message: "The AI fraud model could not be reached." } });
    }
  }

  const { result } = state;
  const percent = result?.available ? Math.round(result.probability * 100) : null;

  return (
    <Card className="mb-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-ink">AI Fraud Model</h3>
          <p className="mt-1 text-sm text-muted">
            Random Forest model trained on historical claims, scoring this claim's live data.
          </p>
        </div>
        <Button onClick={handleRun} isLoading={state.status === "running"} disabled={state.status === "running"}>
          <BrainCircuit className="h-4 w-4" aria-hidden="true" />
          Run AI Model
        </Button>
      </div>

      {result && !result.available && (
        <p className="mt-4 rounded-card border border-border bg-surface p-3 text-sm text-muted">{result.message}</p>
      )}

      {result?.available && (
        <div className="mt-4 space-y-4 border-t border-border pt-4">
          <div className="flex flex-wrap items-center gap-6">
            <div>
              <p className="text-xs uppercase tracking-wide text-muted">Fraud probability</p>
              <p className="text-2xl font-semibold text-ink">{percent}%</p>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-muted">Risk level</p>
              <div className="mt-1">
                <StatusBadge label={RISK_LABEL[result.risk_level] ?? result.risk_level} tone={RISK_TONE[result.risk_level] ?? "neutral"} />
              </div>
            </div>
            <div>
              <p className="text-xs uppercase tracking-wide text-muted">Data used</p>
              <p className="text-sm text-ink">
                {result.features_present} of {result.features_total} model features available
              </p>
            </div>
          </div>

          <div>
            <h4 className="mb-2 text-sm font-semibold text-ink">Top reasons (SHAP explanation)</h4>
            {result.top_factors.length === 0 ? (
              <p className="text-sm text-muted">No factor pushed this claim's risk up.</p>
            ) : (
              <ol className="space-y-2" aria-label="Top model reasons">
                {result.top_factors.map((factor, index) => (
                  <li key={factor.feature} className="rounded-card border border-border p-3 text-sm">
                    <span className="font-medium text-ink">
                      {index + 1}. {factor.label}
                    </span>
                    <span className="text-muted"> = {factor.value}</span>
                    <p className="mt-1 text-muted">{factor.reason}</p>
                  </li>
                ))}
              </ol>
            )}
          </div>

          <p className="text-xs text-muted">
            {result.model} · {result.training_data}
            {result.test_metrics
              ? ` · test PR-AUC ${result.test_metrics.pr_auc.toFixed(2)}, ROC-AUC ${result.test_metrics.roc_auc.toFixed(2)}`
              : ""}
          </p>
        </div>
      )}

      <p className="mt-4 flex items-center gap-2 rounded-card border border-brand-200 bg-brand-50 p-3 text-sm text-brand-800">
        <Info className="h-4 w-4 shrink-0" aria-hidden="true" />
        Prototype model trained on synthetic data. A screening signal, not proof of fraud. Final claim decision remains
        with the Claims Officer.
      </p>
    </Card>
  );
}
