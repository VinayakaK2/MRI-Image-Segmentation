import { Fragment, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import type { ExperimentsResponse } from "@/types/api";
import {
  formatConfidenceInterval,
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatSignedPercent,
  formatStatisticalOutcome,
} from "@/utils/formatters";

interface ExperimentOverviewTableProps {
  experiments: ExperimentsResponse | undefined;
  lockedPhase?: 4 | 5;
}

type ExperimentTab = "phase4" | "phase5";

const CONFOUNDED_CLAHE_FAMILIES = new Set([
  "family_2_clahe_alone",
  "family_3_clahe_plus_postproc",
]);

/** Section H: Factual Research Experiment Overview backed strictly by GET /api/v1/experiments. */
export function ExperimentOverviewTable({
  experiments,
  lockedPhase,
}: ExperimentOverviewTableProps) {
  const [activeTab, setActiveTab] = useState<ExperimentTab>(
    lockedPhase === 5 ? "phase5" : "phase4"
  );
  const [selectedFamilyId, setSelectedFamilyId] = useState<string>("all");
  const [expandedRowKey, setExpandedRowKey] = useState<string | null>(null);

  const effectiveTab: ExperimentTab =
    lockedPhase === 4 ? "phase4" : lockedPhase === 5 ? "phase5" : activeTab;

  const phase4 = experiments?.phase4;
  const phase5 = experiments?.phase5;

  const phase4Count = phase4?.conditions.length ?? 0;
  const phase5Families = phase5?.families ?? [];
  const allPhase5Rows = phase5Families.flatMap((f) => f.hypotheses);
  const filteredPhase5Rows =
    selectedFamilyId === "all"
      ? allPhase5Rows
      : allPhase5Rows.filter((row) => row.family_id === selectedFamilyId);

  const toggleRow = (key: string) => {
    setExpandedRowKey((prev) => (prev === key ? null : key));
  };

  return (
    <section
      id={lockedPhase ? undefined : "experiment-overview"}
      aria-labelledby="experiment-overview-heading"
      className="scroll-mt-28 rounded-2xl border border-border-subtle/85 bg-surface p-6 sm:p-7"
    >
      <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="space-y-1">
          <h2 id="experiment-overview-heading" className="text-[17px] font-semibold text-ink">
            Research Experiment Overview
          </h2>
          <p className="text-xs leading-relaxed text-ink-secondary">
            Primary paired Student&apos;s t-test (n=15, df=14) with family-local Holm correction; click any row for raw/adjusted p-values, Wilcoxon sensitivity, and 95% CI
          </p>
        </div>

        {!lockedPhase && (
          <div
            role="tablist"
            aria-label="Experiment phase selector"
            className="inline-flex shrink-0 rounded-xl border border-border-subtle bg-surface-secondary p-0.5 text-xs"
          >
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "phase4"}
              onClick={() => {
                setActiveTab("phase4");
                setExpandedRowKey(null);
              }}
              className={`whitespace-nowrap rounded-[10px] px-3 py-1.5 font-medium transition-colors ${
                effectiveTab === "phase4"
                  ? "bg-surface text-ink shadow-sm"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              Phase 4 · Robustness ({phase4Count})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "phase5"}
              onClick={() => {
                setActiveTab("phase5");
                setExpandedRowKey(null);
              }}
              className={`whitespace-nowrap rounded-[10px] px-3 py-1.5 font-medium transition-colors ${
                effectiveTab === "phase5"
                  ? "bg-surface text-ink shadow-sm"
                  : "text-ink-secondary hover:text-ink"
              }`}
            >
              Phase 5 · Hypotheses ({allPhase5Rows.length})
            </button>
          </div>
        )}
      </div>

      {effectiveTab === "phase4" && (
        <>
          {!phase4 || !phase4.available || phase4.conditions.length === 0 ? (
            <EmptyStatePanel
              title="No Phase 4 condition records"
              message={phase4?.error ?? "Phase 4 robustness artifacts were not returned."}
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[820px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-border-subtle text-ink-secondary">
                    <th className="w-8 py-2 pr-2 font-semibold">
                      <span className="sr-only">Details</span>
                    </th>
                    <th className="py-2 pr-3 font-semibold">Condition</th>
                    <th className="py-2 pr-3 font-semibold">Patient-level (n=15)</th>
                    <th className="py-2 pr-3 font-semibold">Slice-level (n=131)</th>
                    <th className="py-2 pr-3 font-semibold">Paired Δ (Patient)</th>
                    <th className="py-2 pr-3 font-semibold">Raw p (t-test)</th>
                    <th className="py-2 pr-3 font-semibold">Holm-adj. p (m=9)</th>
                    <th className="py-2 font-semibold">Statistical Result</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle">
                  {phase4.conditions.map((cond) => {
                    const p3d = cond.patient_level_summary?.mean_dice_foreground;
                    const s2d = cond.slice_level?.mean_dice_foreground;
                    const comp = cond.statistical_comparison_vs_clean;
                    const rowKey = `p4-${cond.condition_id}`;
                    const isExpanded = expandedRowKey === rowKey;
                    const outcome = comp
                      ? formatStatisticalOutcome(comp.significance_decision, comp.mean_difference)
                      : formatStatisticalOutcome("Reference Baseline", 0);

                    return (
                      <Fragment key={cond.condition_id}>
                        <tr className="hover:bg-surface-secondary/40">
                          <td className="py-2 pr-2">
                            <button
                              type="button"
                              onClick={() => toggleRow(rowKey)}
                              aria-expanded={isExpanded}
                              aria-label={`Inspect statistics for ${cond.display_name}`}
                              className="inline-flex h-6 w-6 items-center justify-center rounded-md text-ink-secondary hover:bg-surface-secondary hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                            >
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                              )}
                            </button>
                          </td>
                          <td className="py-2 pr-3 font-medium text-ink">{cond.display_name}</td>
                          <td className="py-2 pr-3 font-mono text-ink">
                            {p3d ? `${formatScore(p3d.mean, 4)} ± ${p3d.std.toFixed(4)}` : "—"}
                          </td>
                          <td className="py-2 pr-3 font-mono text-ink">{formatScore(s2d, 4)}</td>
                          <td className="py-2 pr-3 font-mono text-ink">
                            {comp ? formatSignedDelta(comp.mean_difference, 4) : "Reference"}
                          </td>
                          <td className="py-2 pr-3 font-mono text-ink">
                            {comp ? formatPValue(comp.paired_t_pvalue_raw) : "N/A"}
                          </td>
                          <td className="py-2 pr-3 font-mono text-ink">
                            {comp ? formatPValue(comp.paired_t_pvalue_holm) : "N/A"}
                          </td>
                          <td className="py-2">
                            <StatusBadge tone={outcome.tone} wrap>
                              {outcome.label}
                            </StatusBadge>
                          </td>
                        </tr>
                        {isExpanded && (
                          <tr className="bg-surface-secondary/35">
                            <td colSpan={8} className="px-4 py-3 text-[11px] text-ink-secondary">
                              {comp ? (
                                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                                  <div>
                                    <span className="font-semibold text-ink">Primary Test: </span>
                                    Paired Student&apos;s t-test (n={comp.n_patients}, df={comp.degrees_of_freedom})
                                    <div className="mt-0.5 font-mono">
                                      t = {comp.paired_t_statistic.toFixed(4)}, raw p = {formatPValue(comp.paired_t_pvalue_raw)}, Holm p = {formatPValue(comp.paired_t_pvalue_holm)}
                                    </div>
                                  </div>
                                  <div>
                                    <span className="font-semibold text-ink">Sensitivity (Wilcoxon): </span>
                                    Signed-rank test
                                    <div className="mt-0.5 font-mono">
                                      W = {comp.wilcoxon_statistic.toFixed(1)}, raw p = {formatPValue(comp.wilcoxon_pvalue_raw)}, Holm p = {formatPValue(comp.wilcoxon_pvalue_holm)}
                                    </div>
                                  </div>
                                  <div>
                                    <span className="font-semibold text-ink">Effect &amp; Correction Scope: </span>
                                    {comp.correction_family_scope}
                                    <div className="mt-0.5 font-mono">
                                      Δ = {formatSignedDelta(comp.mean_difference, 4)} ({formatSignedPercent(comp.mean_relative_change_pct_patient_wise, 2)}) · Score 95% CI {formatConfidenceInterval(p3d?.ci_95_lower, p3d?.ci_95_upper, 4)}
                                    </div>
                                  </div>
                                </div>
                              ) : (
                                <div>
                                  <span className="font-semibold text-ink">Clean Benchmark Reference: </span>
                                  Patient-level pooled Dice {formatScore(p3d?.mean, 4)} ± {p3d?.std.toFixed(4)} (95% CI{" "}
                                  <span className="font-mono">{formatConfidenceInterval(p3d?.ci_95_lower, p3d?.ci_95_upper, 4)}</span>
                                  , n=15); Slice-level unweighted mean {formatScore(s2d, 4)} (n=131 nested slices).
                                </div>
                              )}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      {effectiveTab === "phase5" && (
        <>
          {!phase5 || !phase5.available || allPhase5Rows.length === 0 ? (
            <EmptyStatePanel
              title="No Phase 5 hypothesis records"
              message={phase5?.error ?? "Phase 5 mitigation artifacts were not returned."}
            />
          ) : (
            <div className="space-y-3">
              {/* Family filter pills keep long 19-row hypothesis inspection compact */}
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setSelectedFamilyId("all");
                    setExpandedRowKey(null);
                  }}
                  aria-pressed={selectedFamilyId === "all"}
                  className={`rounded-lg border px-2.5 py-1 font-medium transition-colors ${
                    selectedFamilyId === "all"
                      ? "border-accent bg-accent-subtle text-accent"
                      : "border-border-subtle bg-surface-secondary/50 text-ink-secondary hover:text-ink"
                  }`}
                >
                  All Families ({allPhase5Rows.length})
                </button>
                {phase5Families.map((fam) => (
                  <button
                    key={fam.family_id}
                    type="button"
                    onClick={() => {
                      setSelectedFamilyId(fam.family_id);
                      setExpandedRowKey(null);
                    }}
                    aria-pressed={selectedFamilyId === fam.family_id}
                    className={`rounded-lg border px-2.5 py-1 font-medium transition-colors ${
                      selectedFamilyId === fam.family_id
                        ? "border-accent bg-accent-subtle text-accent"
                        : "border-border-subtle bg-surface-secondary/50 text-ink-secondary hover:text-ink"
                    }`}
                  >
                    {fam.family_name}
                  </button>
                ))}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[880px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-border-subtle text-ink-secondary">
                      <th className="w-8 py-2 pr-2 font-semibold">
                        <span className="sr-only">Details</span>
                      </th>
                      <th className="py-2 pr-3 font-semibold">Holm Family (Local)</th>
                      <th className="py-2 pr-3 font-semibold">Condition</th>
                      <th className="py-2 pr-3 font-semibold">Patient-level (n=15)</th>
                      <th className="py-2 pr-3 font-semibold">Slice-level (n=131)</th>
                      <th className="py-2 pr-3 font-semibold">Paired Δ (Patient)</th>
                      <th className="py-2 pr-3 font-semibold">Raw p (t-test)</th>
                      <th className="py-2 pr-3 font-semibold">Holm-adj. p (Local)</th>
                      <th className="py-2 font-semibold">Statistical Result</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border-subtle">
                    {filteredPhase5Rows.map((hyp) => {
                      const rowKey = `p5-${hyp.family_id}-${hyp.condition_id}`;
                      const isExpanded = expandedRowKey === rowKey;
                      const outcome = formatStatisticalOutcome(
                        hyp.significance_decision,
                        hyp.mean_difference,
                        { confounded: CONFOUNDED_CLAHE_FAMILIES.has(hyp.family_id) }
                      );

                      return (
                        <Fragment key={`${hyp.family_id}-${hyp.condition_id}`}>
                          <tr className="hover:bg-surface-secondary/40">
                            <td className="py-2 pr-2">
                              <button
                                type="button"
                                onClick={() => toggleRow(rowKey)}
                                aria-expanded={isExpanded}
                                aria-label={`Inspect statistics for ${hyp.family_name} ${hyp.condition_id}`}
                                className="inline-flex h-6 w-6 items-center justify-center rounded-md text-ink-secondary hover:bg-surface-secondary hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                              >
                                {isExpanded ? (
                                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                                ) : (
                                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                                )}
                              </button>
                            </td>
                            <td className="py-2 pr-3 font-medium text-ink">{hyp.family_name}</td>
                            <td className="py-2 pr-3 text-ink-secondary">{hyp.condition_id}</td>
                            <td className="py-2 pr-3 font-mono text-ink">
                              {formatScore(hyp.patient_dice_fg_mean, 4)} ±{" "}
                              {hyp.patient_dice_fg_std.toFixed(4)}
                            </td>
                            <td className="py-2 pr-3 font-mono text-ink">
                              {formatScore(hyp.slice_dice_fg, 4)}
                            </td>
                            <td className="py-2 pr-3 font-mono text-ink">
                              {formatSignedDelta(hyp.mean_difference, 4)}
                            </td>
                            <td className="py-2 pr-3 font-mono text-ink">
                              {formatPValue(hyp.paired_t_pvalue_raw)}
                            </td>
                            <td className="py-2 pr-3 font-mono text-ink">
                              {formatPValue(hyp.paired_t_pvalue_holm)}
                            </td>
                            <td className="py-2">
                              <StatusBadge tone={outcome.tone} wrap>
                                {outcome.label}
                              </StatusBadge>
                            </td>
                          </tr>
                          {isExpanded && (
                            <tr className="bg-surface-secondary/35">
                              <td colSpan={9} className="px-4 py-3 text-[11px] text-ink-secondary">
                                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                                  <div>
                                    <span className="font-semibold text-ink">Primary Paired t-test: </span>
                                    n={hyp.n_patients}, df={hyp.degrees_of_freedom}
                                    <div className="mt-0.5 font-mono">
                                      t = {hyp.paired_t_statistic.toFixed(4)}, raw p = {formatPValue(hyp.paired_t_pvalue_raw)}, Holm p = {formatPValue(hyp.paired_t_pvalue_holm)}
                                    </div>
                                  </div>
                                  <div>
                                    <span className="font-semibold text-ink">Sensitivity (Wilcoxon): </span>
                                    Signed-rank test
                                    <div className="mt-0.5 font-mono">
                                      W = {hyp.wilcoxon_w_statistic.toFixed(1)}, raw p = {formatPValue(hyp.wilcoxon_pvalue_raw)}, Holm p = {formatPValue(hyp.wilcoxon_pvalue_holm)}
                                    </div>
                                  </div>
                                  <div>
                                    <span className="font-semibold text-ink">Paired Effect &amp; Family Scope: </span>
                                    {hyp.correction_family_scope}
                                    <div className="mt-0.5 font-mono">
                                      Δ = {formatSignedDelta(hyp.mean_difference, 4)} ± {hyp.std_difference.toFixed(4)} (SE {hyp.se_difference.toFixed(4)}, d={hyp.effect_size_cohens_d.toFixed(2)}), 95% CI {formatConfidenceInterval(hyp.ci_95_lower, hyp.ci_95_upper, 4)}
                                    </div>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
