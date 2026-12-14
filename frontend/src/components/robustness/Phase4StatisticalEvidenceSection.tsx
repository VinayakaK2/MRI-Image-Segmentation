import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { Phase4Payload } from "@/types/api";
import {
  formatConfidenceInterval,
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatStatisticalOutcome,
} from "@/utils/formatters";

interface Phase4StatisticalEvidenceSectionProps {
  phase4: Phase4Payload | null | undefined;
}

/** Section I: Collapsed-by-default statistical evidence separating paired t-test and Wilcoxon test columns. */
export function Phase4StatisticalEvidenceSection({
  phase4,
}: Phase4StatisticalEvidenceSectionProps) {
  const [expanded, setExpanded] = useState(false);

  if (!phase4 || !phase4.available || phase4.conditions.length === 0) {
    return null;
  }

  const nonCleanConditions = phase4.conditions.filter(
    (c) => c.condition_id !== "clean_baseline" && c.statistical_comparison_vs_clean
  );

  return (
    <section
      aria-labelledby="phase4-stats-heading"
      className="space-y-4 border-t border-border-subtle/80 pt-10"
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-4 rounded-2xl border border-border-subtle/85 bg-surface px-6 py-4 text-left transition-colors hover:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
      >
        <div className="flex items-center gap-3">
          {expanded ? (
            <ChevronDown className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          )}
          <div>
            <h2 id="phase4-stats-heading" className="text-base font-semibold text-ink">
              Statistical Evidence (Phase 4 Hypothesis Tests)
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Paired Student&apos;s t-test and Wilcoxon signed-rank sensitivity across 9 Phase 4 stress conditions (n={phase4.n_patients ?? 15}, Holm-adjusted within Phase 4)
            </p>
          </div>
        </div>
        <StatusBadge tone="neutral">{expanded ? "Hide" : "Expand"}</StatusBadge>
      </button>

      {expanded && (
        <div className="space-y-6 rounded-2xl border border-border-subtle/85 bg-surface p-6">
          {/* Canonical Interpretation Summary */}
          <div className="grid grid-cols-1 gap-4 border-b border-border-subtle/70 pb-5 text-xs leading-relaxed text-ink-secondary md:grid-cols-3">
            <div>
              <span className="font-semibold text-ink">Gaussian Blur: </span>
              Moderate and severe Gaussian blur showed statistically significant degradation after Holm adjustment (m=9).
            </div>
            <div>
              <span className="font-semibold text-ink">Contrast Reduction: </span>
              Severe contrast reduction showed statistically significant degradation after Holm adjustment; mild and moderate tiers did not.
            </div>
            <div>
              <span className="font-semibold text-ink">Gaussian Noise: </span>
              Severe Gaussian noise showed only small nominal unadjusted change and was not statistically significant after Holm adjustment (this does not imply zero effect).
            </div>
          </div>

          <p className="text-xs leading-relaxed text-ink-secondary">
            <span className="font-semibold text-ink">Correction scope &amp; test separation: </span>
            Primary inference uses two-tailed paired Student&apos;s t-tests on patient-level pooled foreground Dice (n={phase4.n_patients ?? 15} independent patients, df=14). Holm-Bonferroni adjustment is scoped strictly across the m=9 Phase 4 degradation conditions—not globally across Phase 4 and Phase 5. Non-parametric Wilcoxon signed-rank statistics are shown separately below without mixing test metrics.
          </p>

          {/* Primary Paired Student's t-test Table */}
          <div className="space-y-2">
            <h3 className="text-sm font-semibold text-ink">
              Primary Test: Two-Tailed Paired Student&apos;s t-test (n=15, df=14, Holm m=9)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-border-subtle text-ink-secondary">
                    <th className="py-2 pr-3 font-semibold">Condition</th>
                    <th className="py-2 pr-3 font-semibold">Corrupt Dice</th>
                    <th className="py-2 pr-3 font-semibold">Mean Diff (vs Clean)</th>
                    <th className="py-2 pr-3 font-semibold">95% CI (Score)</th>
                    <th className="py-2 pr-3 font-semibold">t-statistic</th>
                    <th className="py-2 pr-3 font-semibold">Raw p (t-test)</th>
                    <th className="py-2 pr-3 font-semibold">Holm p (t-test)</th>
                    <th className="py-2 font-semibold">Outcome</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle/70">
                  {nonCleanConditions.map((cond) => {
                    const stat = cond.statistical_comparison_vs_clean!;
                    const diceSummary = cond.patient_level_summary?.mean_dice_foreground;
                    const outcome = formatStatisticalOutcome(
                      stat.significance_decision,
                      stat.mean_difference
                    );
                    return (
                      <tr key={cond.condition_id}>
                        <td className="py-2.5 pr-3 font-medium text-ink">{cond.display_name}</td>
                        <td className="py-2.5 pr-3 font-mono text-ink">
                          {formatScore(stat.mean_corrupt, 4)}
                          {diceSummary?.std != null ? ` ± ${diceSummary.std.toFixed(4)}` : ""}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-ink">
                          {formatSignedDelta(stat.mean_difference, 4)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-ink-secondary">
                          {formatConfidenceInterval(
                            diceSummary?.ci_95_lower,
                            diceSummary?.ci_95_upper,
                            4
                          )}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-ink">
                          {stat.paired_t_statistic.toFixed(4)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-ink">
                          {formatPValue(stat.paired_t_pvalue_raw)}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-ink">
                          {formatPValue(stat.paired_t_pvalue_holm)}
                        </td>
                        <td className="py-2.5">
                          <StatusBadge tone={outcome.tone} wrap>
                            {outcome.label}
                          </StatusBadge>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Separate Non-Parametric Wilcoxon Sensitivity Table */}
          <div className="space-y-2 border-t border-border-subtle/70 pt-4">
            <h3 className="text-sm font-semibold text-ink">
              Sensitivity Analysis: Wilcoxon Signed-Rank Test (n=15, Holm m=9)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-border-subtle text-ink-secondary">
                    <th className="py-2 pr-3 font-semibold">Condition</th>
                    <th className="py-2 pr-3 font-semibold">W Statistic</th>
                    <th className="py-2 pr-3 font-semibold">Raw p (Wilcoxon)</th>
                    <th className="py-2 font-semibold">Holm p (Wilcoxon)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle/70">
                  {nonCleanConditions.map((cond) => {
                    const stat = cond.statistical_comparison_vs_clean!;
                    return (
                      <tr key={`${cond.condition_id}-wilcoxon`}>
                        <td className="py-2 pr-3 font-medium text-ink">{cond.display_name}</td>
                        <td className="py-2 pr-3 font-mono text-ink">
                          {stat.wilcoxon_statistic.toFixed(1)}
                        </td>
                        <td className="py-2 pr-3 font-mono text-ink">
                          {formatPValue(stat.wilcoxon_pvalue_raw)}
                        </td>
                        <td className="py-2 font-mono text-ink">
                          {formatPValue(stat.wilcoxon_pvalue_holm)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
