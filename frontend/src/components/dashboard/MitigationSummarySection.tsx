import { AlertCircle } from "lucide-react";
import { StatusBadge, type StatusTone } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import type { Phase5FamilyGroup, Phase5Payload } from "@/types/api";
import {
  formatConfidenceInterval,
  formatPValue,
  formatScore,
  formatSignedDelta,
} from "@/utils/formatters";

interface MitigationSummarySectionProps {
  phase5: Phase5Payload | null | undefined;
}

interface FamilyInterpretation {
  verdict: string;
  tone: StatusTone;
  summary: string;
  limitation: string;
}

function interpretFamily(family: Phase5FamilyGroup): FamilyInterpretation {
  const sigItems = family.hypotheses.filter(
    (h) => h.significance_decision === "Significant"
  );
  const nominalItems = family.hypotheses.filter(
    (h) => h.significance_decision === "Nominal Only (Unadjusted)"
  );

  if (family.family_id === "family_1_postproc_alone") {
    return {
      verdict: sigItems.length > 0 ? "Significant improvement after Holm" : "Not significant after Holm (inconclusive)",
      tone: nominalItems.length > 0 ? "warning" : "neutral",
      summary:
        nominalItems.length > 0
          ? `0 of ${family.hypothesis_count_m} tests passed family-local Holm correction; ${nominalItems[0].condition_id} reached nominal unadjusted Wilcoxon only (W raw p=${formatPValue(nominalItems[0].wilcoxon_pvalue_raw)}, t raw p=${formatPValue(nominalItems[0].paired_t_pvalue_raw)}, t Holm p=${formatPValue(nominalItems[0].paired_t_pvalue_holm)}).`
          : `No statistically significant improvement across ${family.hypothesis_count_m} conditions after family-local Holm correction.`,
      limitation:
        "Small positive deltas (+0.0014 to +0.0140 Dice) do not establish reliable recovery.",
    };
  }

  if (
    family.family_id === "family_2_clahe_alone" ||
    family.family_id === "family_3_clahe_plus_postproc"
  ) {
    return {
      verdict: "Sig. gain after Holm (attribution-confounded)",
      tone: "warning",
      summary:
        sigItems.length > 0
          ? `${sigItems.length} of ${family.hypothesis_count_m} severe-contrast tests passed family-local Holm (raw p=${formatPValue(sigItems[0].paired_t_pvalue_raw)}, Holm p=${formatPValue(sigItems[0].paired_t_pvalue_holm)}), but forensic audit proved recovery stems from min-max normalization invariance.`
          : "No significant difference under mild/moderate contrast; severe gain is attributable to input re-normalization.",
      limitation:
        "to_unit_interval() is affine-invariant to positive scaling; CLAHE added a net -0.0062 Dice penalty vs. z-score alone.",
    };
  }

  return {
    verdict: "Not significant (negative result)",
    tone: "neutral",
    summary: `0 of ${family.hypothesis_count_m} noise conditions improved (mean Δ ${formatSignedDelta(
      Math.min(...family.hypotheses.map((h) => h.mean_difference))
    )} to ${formatSignedDelta(
      Math.max(...family.hypotheses.map((h) => h.mean_difference))
    )} Dice; all Holm p=1.0000).`,
    limitation:
      "3×3 median filtering slightly degraded clean and noisy slices by smoothing subtle anatomical edges.",
  };
}

/** Section F: Phase 5 mitigation findings preserving the four registered Holm-Bonferroni families. */
export function MitigationSummarySection({ phase5 }: MitigationSummarySectionProps) {
  if (!phase5 || !phase5.available || phase5.families.length === 0) {
    return (
      <section id="phase5-mitigation" aria-labelledby="mitigation-summary-heading" className="scroll-mt-20">
        <h2 id="mitigation-summary-heading" className="mb-3 text-[18px] font-semibold text-ink">
          Phase 5 Mitigation Findings
        </h2>
        <EmptyStatePanel
          title="Phase 5 mitigation artifacts unavailable"
          message={phase5?.error ?? "No verified Phase 5 mitigation results were returned by the backend."}
        />
      </section>
    );
  }

  const claheAudit = phase5.clahe_invariance_summary;
  const causal = claheAudit?.causal_decomposition;

  return (
    <section id="phase5-mitigation" aria-labelledby="mitigation-summary-heading" className="scroll-mt-20 space-y-3.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 id="mitigation-summary-heading" className="text-[18px] font-semibold text-ink">
            Phase 5 Mitigation Findings
          </h2>
          <p className="mt-0.5 text-xs text-ink-secondary">
            4 pre-registered hypothesis families ({phase5.total_primary_hypotheses} tests total) · Paired t-test (n=15, df=14) with family-local Holm correction (α=0.05 per family, not global across 19 tests)
          </p>
        </div>
      </div>

      {/* Forensic CLAHE normalization-invariance callout derived directly from preprocessing_stage_analysis.json */}
      {causal && (
        <div className="rounded-card border border-border-subtle bg-surface p-3.5">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-lg bg-[var(--status-warning-bg)] p-2 text-status-warning">
              <AlertCircle className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="text-xs leading-relaxed text-ink-secondary">
              <span className="font-semibold text-ink">
                Forensic Attribution Note (CLAHE Normalization Invariance):{" "}
              </span>
              On severe contrast reduction (unmitigated {formatScore(causal.severe_unmitigated_dice, 4)}),
              reported CLAHE gain ({formatSignedDelta(causal.clahe_reported_rescue, 4)} to{" "}
              {formatScore(causal.severe_unmitigated_dice + causal.clahe_reported_rescue, 4)}) is{" "}
              <strong className="text-ink">100% reproduced by z-score re-normalization alone</strong>{" "}
              ({formatSignedDelta(causal.zscore_alone_rescue, 4)} to{" "}
              {formatScore(causal.clean_baseline_dice, 4)}), while CLAHE introduced a{" "}
              <strong className="text-ink">
                {formatSignedDelta(causal.clahe_net_effect_relative_to_zscore_alone, 4)}
              </strong>{" "}
              net penalty
              {claheAudit?.stage_C_vs_D_unit_interval && (
                <span>
                  {" "}
                  (max |diff| in unit interval:{" "}
                  <span className="font-mono">
                    {claheAudit.stage_C_vs_D_unit_interval.max_absolute_difference.toExponential(2)}
                  </span>
                  ).
                </span>
              )}
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
        {phase5.families.map((fam) => {
          const interp = interpretFamily(fam);
          const bestHyp = fam.hypotheses.reduce((best, curr) =>
            curr.mean_difference > best.mean_difference ? curr : best
          );

          return (
            <article
              key={fam.family_id}
              className="flex flex-col justify-between rounded-card border border-border-subtle bg-surface p-4"
            >
              <div>
                <div className="flex flex-col gap-2">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-ink">{fam.family_name}</h3>
                      <p className="mt-0.5 text-xs text-ink-secondary">{fam.intervention_arm}</p>
                    </div>
                    <StatusBadge tone={interp.tone} wrap>
                      {interp.verdict}
                    </StatusBadge>
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2 rounded-xl border border-border-subtle bg-surface-secondary/50 p-3 text-xs sm:grid-cols-4">
                  <div>
                    <div className="text-[11px] text-ink-secondary">Family Size</div>
                    <div className="mt-0.5 font-mono font-semibold text-ink">
                      m = {fam.hypothesis_count_m} (n={bestHyp.n_patients})
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Best Δ (3D)</div>
                    <div className="mt-0.5 font-mono font-semibold text-ink">
                      {formatSignedDelta(bestHyp.mean_difference, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Raw p (t-test)</div>
                    <div className="mt-0.5 font-mono font-semibold text-ink">
                      {formatPValue(bestHyp.paired_t_pvalue_raw)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Holm p (m={fam.hypothesis_count_m})</div>
                    <div className="mt-0.5 font-mono font-semibold text-ink">
                      {formatPValue(bestHyp.paired_t_pvalue_holm)}
                    </div>
                  </div>
                </div>

                <p className="mt-2.5 text-xs leading-relaxed text-ink">{interp.summary}</p>
                <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
                  <span className="font-medium text-ink">Limitation:</span> {interp.limitation}
                </p>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border-subtle pt-2 text-[11px] text-ink-secondary">
                <span>Family-local Holm scope: {fam.correction_scope}</span>
                <span className="font-mono">
                  Best 95% CI {formatConfidenceInterval(bestHyp.ci_95_lower, bestHyp.ci_95_upper, 4)}
                </span>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
