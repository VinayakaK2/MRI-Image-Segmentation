import { useState } from "react";
import { AlertCircle, ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge, type StatusTone } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import { ExperimentOverviewTable } from "@/components/dashboard/ExperimentOverviewTable";
import type { ExperimentsResponse, Phase5FamilyGroup } from "@/types/api";
import {
  formatConfidenceInterval,
  formatPValue,
  formatScore,
  formatSignedDelta,
} from "@/utils/formatters";

interface MitigationNarrativeSectionProps {
  experiments: ExperimentsResponse;
}

interface FamilyNarrative {
  purpose: string;
  badge: string;
  tone: StatusTone;
  conclusion: string;
  cannotConclude: string;
}

function buildFamilyNarrative(fam: Phase5FamilyGroup): FamilyNarrative {
  const sigCount = fam.hypotheses.filter((h) => h.significance_decision === "Significant").length;

  if (fam.family_id === "family_1_postproc_alone") {
    return {
      purpose:
        "Remove small isolated false-positive fragments outside the main cardiac structure and fill tiny holes (≤16 pixels) inside the myocardium after segmentation.",
      badge: `${sigCount}/${fam.hypothesis_count_m} Holm-significant (inconclusive)`,
      tone: "warning",
      conclusion:
        "Across all 10 conditions, none passed family-local Holm multiple-comparison adjustment. Severe blur showed only a small unadjusted Wilcoxon shift (+0.0140 Dice; raw t-test p=0.0594, Holm-adjusted p=0.5942).",
      cannotConclude:
        "Cannot conclude reliable contour recovery after blurring or noise.",
    };
  }

  if (fam.family_id === "family_2_clahe_alone") {
    return {
      purpose:
        "Apply local contrast equalization (CLAHE, clip=0.01, 16×16 grid) before feeding the MRI into the model to test contrast-loss recovery.",
      badge: "Attribution-confounded by normalization",
      tone: "warning",
      conclusion:
        "Under severe contrast loss, reported Dice rose +0.0738 (raw p=0.0010, family-local Holm p=0.0031), but Z-score re-normalization alone recovered +0.0800 while CLAHE added a net -0.0062 penalty.",
      cannotConclude:
        "Apparent CLAHE recovery cannot be attributed to CLAHE itself; mild and moderate tiers were also non-significant.",
    };
  }

  if (fam.family_id === "family_3_clahe_plus_postproc") {
    return {
      purpose:
        "Combine CLAHE local contrast adjustment with morphological contour cleanup under contrast reduction.",
      badge: "Attribution-confounded by normalization",
      tone: "warning",
      conclusion:
        "Under severe contrast loss, reported Dice rose +0.0763 (raw p=8.50e-4, family-local Holm p=0.0025), driven by the same Z-score normalization invariance confound identified in CLAHE alone.",
      cannotConclude:
        "Cannot conclude that CLAHE + post-processing independently restored contrast-degraded anatomy.",
    };
  }

  return {
    purpose:
      "Apply a 3×3 median smoothing filter with morphological cleanup prior to segmentation to reduce speckle noise.",
    badge: "0/3 improved (negative result)",
    tone: "neutral",
    conclusion:
      "None of the 3 Gaussian noise conditions improved; patient-level Dice shifted neutrally to slightly downward (-0.0029 to -0.0003 Dice; severe raw p=0.9596, Holm p=1.0000).",
    cannotConclude:
      "Median smoothing slightly softened cardiac edges without improving boundary delineation.",
  };
}

function formatShortConditionLabel(severity: string, family: string): string {
  const familyShort =
    family === "contrast_reduction"
      ? "contrast"
      : family === "gaussian_blur"
        ? "blur"
        : family === "gaussian_noise"
          ? "noise"
          : family.replace(/_/g, " ");
  return `${severity} ${familyShort}`;
}

/** Section 6: Doctor-first Phase 5 Mitigation narrative with prominent CLAHE confound disclosure & Level-3 table. */
export function MitigationNarrativeSection({ experiments }: MitigationNarrativeSectionProps) {
  const [showAllHypotheses, setShowAllHypotheses] = useState(false);

  const phase5 = experiments.phase5;
  if (!phase5 || !phase5.available || phase5.families.length === 0) {
    return (
      <section id="mitigation-experiments" aria-labelledby="mitigation-section-heading" className="scroll-mt-20">
        <h2 id="mitigation-section-heading" className="mb-3 text-[18px] font-semibold text-ink">
          Mitigation Experiments (Phase 5)
        </h2>
        <EmptyStatePanel
          title="Phase 5 mitigation artifacts unavailable"
          message={phase5?.error ?? "Phase 5 mitigation results were not returned by the backend."}
        />
      </section>
    );
  }

  const claheAudit = phase5.clahe_invariance_summary;
  const causal = claheAudit?.causal_decomposition;

  return (
    <section
      id="mitigation-experiments"
      aria-labelledby="mitigation-section-heading"
      className="scroll-mt-28 space-y-10 border-t border-border-subtle/80 pt-12 sm:pt-14"
    >
      <div className="max-w-3xl space-y-2">
        <h2 id="mitigation-section-heading" className="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
          Mitigation Experiments &amp; Normalization Audit (Phase 5)
        </h2>
        <p className="max-w-[66ch] text-sm leading-[1.7] text-ink-secondary">
          Four candidate preprocessing and contour-cleanup strategies were tested across{" "}
          <span className="font-medium text-ink">15 patients</span> (df=14) to determine whether degraded segmentation could be restored reliably. Within each treatment group, Holm-Bonferroni correction adjusted p-values locally across its planned tests ({phase5.total_primary_hypotheses} total comparisons across 4 families). None of the tested strategies established reliable standalone recovery.
        </p>
      </div>

      {/* Calm, High-Clarity CLAHE Causal Attribution Panel (No nested card boxes) */}
      {causal && (
        <div className="space-y-6 rounded-2xl border border-border-subtle/85 border-l-4 border-l-status-warning bg-surface p-6 sm:p-8">
          <div className="flex items-start gap-3.5">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-status-warning" aria-hidden="true" />
            <div className="max-w-[68ch] space-y-2">
              <div className="text-base font-semibold text-ink">
                Critical Forensic Finding: Apparent CLAHE Recovery Was Explained by Normalization Behaviour
              </div>
              <p className="text-sm leading-[1.7] text-ink-secondary">
                Apparent CLAHE recovery under severe contrast reduction <span className="font-medium text-ink">cannot be attributed to CLAHE itself</span>. Because unit-interval min-max and Z-score normalization cancel linear contrast attenuation (max tensor |diff| ={" "}
                <span className="font-mono text-xs text-ink">
                  {claheAudit?.stage_C_vs_D_unit_interval?.max_absolute_difference.toExponential(2) ?? "2.38e-7"}
                </span>
                ), Z-score normalization alone recovered more Dice than CLAHE—leaving CLAHE with a net{" "}
                <span className="font-semibold text-ink">
                  {formatSignedDelta(causal.clahe_net_effect_relative_to_zscore_alone, 4)} Dice penalty
                </span>
                .
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-y-5 border-t border-border-subtle/60 pt-5 sm:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-border-subtle/60">
            <div className="space-y-1 lg:pr-6">
              <div className="text-xs text-ink-secondary">Severe Contrast (Unmitigated)</div>
              <div className="font-mono text-xl font-semibold text-ink tabular-nums">
                Dice {formatScore(causal.severe_unmitigated_dice, 4)}
              </div>
              <div className="text-xs text-ink-secondary">Patient-level pooled (n=15)</div>
            </div>
            <div className="space-y-1 lg:px-6">
              <div className="text-xs text-ink-secondary">CLAHE-Reported Improvement</div>
              <div className="font-mono text-xl font-semibold text-ink tabular-nums">
                {formatSignedDelta(causal.clahe_reported_rescue, 4)}
              </div>
              <div className="text-xs text-ink-secondary">
                To {formatScore(causal.severe_unmitigated_dice + causal.clahe_reported_rescue, 4)} Dice
              </div>
            </div>
            <div className="space-y-1 lg:px-6">
              <div className="text-xs text-ink-secondary">Z-Score Normalization Alone</div>
              <div className="font-mono text-xl font-semibold text-ink tabular-nums">
                {formatSignedDelta(causal.zscore_alone_rescue, 4)}
              </div>
              <div className="text-xs text-ink-secondary">
                Restores clean {formatScore(causal.clean_baseline_dice, 4)}
              </div>
            </div>
            <div className="space-y-1 lg:pl-6">
              <div className="text-xs text-ink-secondary">Independent Net CLAHE Effect</div>
              <div className="font-mono text-xl font-semibold text-status-warning tabular-nums">
                {formatSignedDelta(causal.clahe_net_effect_relative_to_zscore_alone, 4)}
              </div>
              <div className="text-xs text-ink-secondary">Dice penalty vs. Z-score alone</div>
            </div>
          </div>
        </div>
      )}

      {/* Four Intervention Family Panels (Clean Open Metric Dividers, Zero Nested Boxes) */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {phase5.families.map((fam) => {
          const narrative = buildFamilyNarrative(fam);
          const bestHyp = fam.hypotheses.reduce((best, curr) =>
            curr.mean_difference > best.mean_difference ? curr : best
          );

          return (
            <article
              key={fam.family_id}
              className="flex flex-col justify-between space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-6 sm:p-7"
            >
              <div className="space-y-4">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                  <div className="space-y-0.5">
                    <h3 className="text-[16px] font-semibold text-ink">{fam.family_name}</h3>
                    <p className="text-xs text-ink-secondary">{fam.intervention_arm}</p>
                  </div>
                  <StatusBadge tone={narrative.tone} wrap>
                    {narrative.badge}
                  </StatusBadge>
                </div>

                <p className="text-[13.5px] leading-[1.65] text-ink-secondary">
                  <span className="font-medium text-ink">Purpose: </span>
                  {narrative.purpose}
                </p>

                {/* Open Hairline-Bounded Metrics Strip */}
                <div className="grid grid-cols-2 gap-4 border-y border-border-subtle/60 py-3.5 text-xs sm:grid-cols-4">
                  <div>
                    <div className="text-[11px] text-ink-secondary">Best Condition</div>
                    <div className="mt-1 font-mono text-xs font-medium text-ink" title={bestHyp.condition_id}>
                      {formatShortConditionLabel(bestHyp.severity, bestHyp.condition_family)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Reported Δ (Patient)</div>
                    <div className="mt-1 font-mono text-sm font-semibold text-ink tabular-nums">
                      {formatSignedDelta(bestHyp.mean_difference, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Raw p (t-test)</div>
                    <div className="mt-1 font-mono text-sm font-medium text-ink tabular-nums">
                      {formatPValue(bestHyp.paired_t_pvalue_raw)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-ink-secondary">Holm-adj. p (m={fam.hypothesis_count_m})</div>
                    <div className="mt-1 font-mono text-sm font-medium text-ink tabular-nums">
                      {formatPValue(bestHyp.paired_t_pvalue_holm)}
                    </div>
                  </div>
                </div>

                <div className="space-y-2">
                  <p className="text-[13.5px] leading-[1.65] text-ink">{narrative.conclusion}</p>
                  <p className="text-xs leading-relaxed text-ink-secondary">
                    <span className="font-medium text-ink">Limit: </span>
                    {narrative.cannotConclude}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap justify-between gap-2 border-t border-border-subtle/60 pt-3 text-xs text-ink-secondary">
                <span>Family-local scope: {fam.correction_scope}</span>
                <span className="font-mono">
                  95% CI {formatConfidenceInterval(bestHyp.ci_95_lower, bestHyp.ci_95_upper, 4)}
                </span>
              </div>
            </article>
          );
        })}
      </div>

      {/* Level 3: Quiet Expandable Full 19-Hypothesis Statistical Table */}
      <div className="space-y-4 pt-1">
        <button
          type="button"
          onClick={() => setShowAllHypotheses((prev) => !prev)}
          aria-expanded={showAllHypotheses}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-accent transition-colors hover:text-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showAllHypotheses ? (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          )}
          <span>
            Inspect All {phase5.total_primary_hypotheses} Phase 5 Hypotheses (Raw &amp; Family-Local Holm p-values, Effect Sizes, 95% CI)
          </span>
        </button>

        {showAllHypotheses && (
          <div>
            <ExperimentOverviewTable experiments={experiments} lockedPhase={5} />
          </div>
        )}
      </div>
    </section>
  );
}
