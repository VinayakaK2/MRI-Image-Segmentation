import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import type { Phase4ConditionRecord, Phase4Payload } from "@/types/api";
import {
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatSignedPercent,
  formatStatisticalOutcome,
} from "@/utils/formatters";

interface RobustnessSummarySectionProps {
  phase4: Phase4Payload | null | undefined;
}

interface FamilyDescriptor {
  familyKey: string;
  title: string;
  interpretation: string;
}

const CORRUPTION_FAMILIES: FamilyDescriptor[] = [
  {
    familyKey: "gaussian_noise",
    title: "Gaussian Noise",
    interpretation:
      "Additive noise caused minimal change across mild–severe tiers; none survived Holm correction (m=9) on the primary t-test.",
  },
  {
    familyKey: "gaussian_blur",
    title: "Gaussian Blur",
    interpretation:
      "Isotropic blur degraded accuracy as edges softened, reaching Holm-corrected significance at moderate and severe tiers.",
  },
  {
    familyKey: "contrast_reduction",
    title: "Contrast Reduction",
    interpretation:
      "Mild and moderate attenuation remained stable; severe attenuation (α=0.25) caused significant degradation after Holm correction.",
  },
];

function getConditionPatientDice(cond: Phase4ConditionRecord | undefined): number | null {
  return cond?.patient_level_summary?.mean_dice_foreground?.mean ?? null;
}

function getConditionPatientStd(cond: Phase4ConditionRecord | undefined): number | null {
  return cond?.patient_level_summary?.mean_dice_foreground?.std ?? null;
}

function getConditionSliceDice(cond: Phase4ConditionRecord | undefined): number | null {
  return cond?.slice_level?.mean_dice_foreground ?? null;
}

/** Section E: Phase 4 controlled robustness findings derived from backend JSON artifacts. */
export function RobustnessSummarySection({ phase4 }: RobustnessSummarySectionProps) {
  const [expandedFamily, setExpandedFamily] = useState<string | null>(null);

  if (!phase4 || !phase4.available || phase4.conditions.length === 0) {
    return (
      <section id="phase4-robustness" aria-labelledby="robustness-summary-heading" className="scroll-mt-20">
        <h2 id="robustness-summary-heading" className="mb-3 text-[18px] font-semibold text-ink">
          Phase 4 Robustness Findings
        </h2>
        <EmptyStatePanel
          title="Phase 4 robustness artifacts unavailable"
          message={phase4?.error ?? "No verified Phase 4 robustness results were returned by the backend."}
        />
      </section>
    );
  }

  return (
    <section id="phase4-robustness" aria-labelledby="robustness-summary-heading" className="scroll-mt-20">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 id="robustness-summary-heading" className="text-[18px] font-semibold text-ink">
            Phase 4 Robustness Findings
          </h2>
          <p className="mt-0.5 text-xs text-ink-secondary">
            Severe-tier impact vs. clean baseline via two-tailed paired Student&apos;s t-test (primary, n={phase4.n_patients ?? 15}, df=14) with family-wise Holm-Bonferroni correction across m=9 conditions
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {CORRUPTION_FAMILIES.map((fam) => {
          const conditions = phase4.conditions.filter((c) => c.family === fam.familyKey);
          const severeCond =
            conditions.find((c) => c.severity === "severe") ?? conditions[conditions.length - 1];
          const severePatientDice = getConditionPatientDice(severeCond);
          const severePatientStd = getConditionPatientStd(severeCond);
          const severeSliceDice = getConditionSliceDice(severeCond);
          const comp = severeCond?.statistical_comparison_vs_clean;
          const outcome = comp
            ? formatStatisticalOutcome(comp.significance_decision, comp.mean_difference)
            : null;
          const isOpen = expandedFamily === fam.familyKey;

          return (
            <article
              key={fam.familyKey}
              className="flex flex-col justify-between rounded-card border border-border-subtle bg-surface p-4"
            >
              <div>
                <div className="flex flex-col gap-2">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-base font-semibold text-ink">{fam.title}</h3>
                      <p className="mt-0.5 text-xs text-ink-secondary">
                        Tiers: {conditions.map((c) => `${c.severity} (${c.param_value})`).join(" · ")}
                      </p>
                    </div>
                  </div>
                  {outcome && (
                    <div>
                      <StatusBadge tone={outcome.tone} wrap>
                        {outcome.label}
                      </StatusBadge>
                    </div>
                  )}
                </div>

                <div className="mt-3 grid grid-cols-2 gap-3 rounded-xl border border-border-subtle bg-surface-secondary/50 p-3">
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      Severe Patient 3D (n=15)
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-ink">
                      {formatScore(severePatientDice, 4)}
                      {severePatientStd !== null && (
                        <span className="ml-1 text-xs font-normal text-ink-secondary">
                          ± {severePatientStd.toFixed(4)}
                        </span>
                      )}
                    </div>
                    {comp && (
                      <div className="text-[11px] text-ink-secondary">
                        Δ {formatSignedDelta(comp.mean_difference, 4)} (
                        {formatSignedPercent(comp.mean_relative_change_pct_patient_wise, 2)})
                      </div>
                    )}
                  </div>
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      Severe Slice 2D (n={phase4.total_test_slices ?? 131})
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-ink">
                      {formatScore(severeSliceDice, 4)}
                    </div>
                    {comp && (
                      <div className="text-[11px] font-mono text-ink-secondary">
                        Raw p={formatPValue(comp.paired_t_pvalue_raw)} · Holm p={formatPValue(comp.paired_t_pvalue_holm)}
                      </div>
                    )}
                  </div>
                </div>

                <p className="mt-2.5 text-xs leading-relaxed text-ink-secondary">
                  {fam.interpretation}
                </p>
              </div>

              <div className="mt-3 border-t border-border-subtle pt-2.5">
                <button
                  type="button"
                  onClick={() => setExpandedFamily(isOpen ? null : fam.familyKey)}
                  aria-expanded={isOpen}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  {isOpen ? (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>All tiers &amp; Wilcoxon sensitivity</span>
                </button>

                {isOpen && (
                  <ul className="mt-2 space-y-1.5 text-[11px] text-ink-secondary">
                    {conditions.map((cond) => {
                      const cStats = cond.statistical_comparison_vs_clean;
                      const tierOut = cStats
                        ? formatStatisticalOutcome(cStats.significance_decision, cStats.mean_difference)
                        : null;
                      return (
                        <li
                          key={cond.condition_id}
                          className="rounded-lg border border-border-subtle bg-surface-secondary/40 px-2.5 py-1.5"
                        >
                          <div className="flex items-center justify-between gap-2 font-medium text-ink">
                            <span className="capitalize">
                              {cond.severity} ({cond.param_value})
                            </span>
                            <span className="font-mono">
                              Δ {formatSignedDelta(cStats?.mean_difference, 4)}
                            </span>
                          </div>
                          {cStats && (
                            <div className="mt-0.5 font-mono text-[10px]">
                              t raw={formatPValue(cStats.paired_t_pvalue_raw)} · Holm={formatPValue(cStats.paired_t_pvalue_holm)} | W raw={formatPValue(cStats.wilcoxon_pvalue_raw)} · Holm={formatPValue(cStats.wilcoxon_pvalue_holm)}
                            </div>
                          )}
                          {tierOut && <div className="mt-0.5 text-[10px]">{tierOut.label}</div>}
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
