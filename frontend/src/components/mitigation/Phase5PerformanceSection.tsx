import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  formatConditionDisplayName,
  MITIGATION_FAMILY_META,
  resolveCanonicalIouPair,
} from "@/components/mitigation/mitigation-metadata";
import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import type { Phase5HypothesisRecord, Phase5Payload } from "@/types/api";
import {
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatStatisticalOutcome,
} from "@/utils/formatters";

interface Phase5PerformanceSectionProps {
  phase5: Phase5Payload | null | undefined;
  selectedFamilyId: MitigationFamilyId;
  selectedConditionId: string;
}

interface ComparisonBarDatum {
  conditionId: string;
  shortLabel: string;
  fullLabel: string;
  baselineDice: number;
  mitigatedDice: number;
  diceDelta: number;
  baselineIou: number | null;
  mitigatedIou: number | null;
  iouDelta: number | null;
  sliceDiceFg: number;
  rawP: number;
  holmP: number;
  outcomeLabel: string;
  nPatients: number;
  familyScope: string;
}

/** Formats concise X-axis condition names for compact before-and-after Phase 5 bars. */
function shortConditionAxisLabel(conditionId: string): string {
  const map: Record<string, string> = {
    clean_baseline: "Clean",
    gaussian_noise_mild: "Noise Mild",
    gaussian_noise_moderate: "Noise Mod",
    gaussian_noise_severe: "Noise Sev",
    gaussian_blur_mild: "Blur Mild",
    gaussian_blur_moderate: "Blur Mod",
    gaussian_blur_severe: "Blur Sev",
    contrast_reduction_mild: "Contrast Mild",
    contrast_reduction_moderate: "Contrast Mod",
    contrast_reduction_severe: "Contrast Sev",
  };
  return map[conditionId] ?? conditionId;
}

/** Custom tooltip clarifying unmitigated vs. mitigated Dice, IoU, and Holm status. */
function MitigationChartTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{ payload: ComparisonBarDatum }>;
}) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }
  const d = payload[0].payload;
  return (
    <div className="max-w-xs rounded-xl border border-border-subtle bg-surface px-3.5 py-2.5 text-xs shadow-lg">
      <div className="font-semibold text-ink">{d.fullLabel}</div>
      <div className="mt-0.5 text-[11px] text-ink-secondary">
        Patient-level pooled Dice (n={d.nPatients})
      </div>
      <dl className="mt-2 space-y-1 font-mono text-[11px] tabular-nums">
        <div className="flex justify-between gap-4">
          <dt className="text-ink-secondary">Unmitigated Dice:</dt>
          <dd className="font-semibold text-ink">{formatScore(d.baselineDice, 4)}</dd>
        </div>
        <div className="flex justify-between gap-4">
          <dt className="text-ink-secondary">Mitigated Dice:</dt>
          <dd className="font-semibold text-ink">{formatScore(d.mitigatedDice, 4)}</dd>
        </div>
        <div className="flex justify-between gap-4">
          <dt className="text-ink-secondary">Dice Change:</dt>
          <dd className="font-semibold text-ink">{formatSignedDelta(d.diceDelta, 4)}</dd>
        </div>
        {d.baselineIou !== null && d.mitigatedIou !== null && (
          <div className="flex justify-between gap-4">
            <dt className="text-ink-secondary">Pooled IoU:</dt>
            <dd className="text-ink">
              {formatScore(d.baselineIou, 4)} → {formatScore(d.mitigatedIou, 4)} (
              {formatSignedDelta(d.iouDelta, 4)})
            </dd>
          </div>
        )}
        <div className="flex justify-between gap-4">
          <dt className="text-ink-secondary">Paired t raw p:</dt>
          <dd className="text-ink">{formatPValue(d.rawP)}</dd>
        </div>
        <div className="flex justify-between gap-4">
          <dt className="text-ink-secondary">Family Holm p:</dt>
          <dd className="text-ink">{formatPValue(d.holmP)}</dd>
        </div>
      </dl>
      <div className="mt-2 border-t border-border-subtle/60 pt-1.5 text-[11px] font-medium text-ink">
        {d.outcomeLabel}
      </div>
    </div>
  );
}

/** Section D: Canonical Phase 5 Before-and-After Performance Comparison. */
export function Phase5PerformanceSection({
  phase5,
  selectedFamilyId,
  selectedConditionId,
}: Phase5PerformanceSectionProps) {
  const familyMeta = MITIGATION_FAMILY_META[selectedFamilyId];
  const activeFamily = phase5?.available
    ? phase5.families.find((f) => f.family_id === selectedFamilyId)
    : undefined;
  const hypotheses: Phase5HypothesisRecord[] = activeFamily?.hypotheses ?? [];
  const isClaheFamily =
    selectedFamilyId === "family_2_clahe_alone" ||
    selectedFamilyId === "family_3_clahe_plus_postproc";

  const chartData = useMemo<ComparisonBarDatum[]>(() => {
    return hypotheses.map((h) => {
      const iouPair = resolveCanonicalIouPair(phase5?.arm_metrics, selectedFamilyId, h.condition_id);
      const outcome = formatStatisticalOutcome(h.significance_decision, h.mean_difference, {
        confounded: isClaheFamily,
      });
      return {
        conditionId: h.condition_id,
        shortLabel: shortConditionAxisLabel(h.condition_id),
        fullLabel: formatConditionDisplayName(h.condition_id),
        baselineDice: h.mean_baseline_dice,
        mitigatedDice: h.mean_mitigated_dice,
        diceDelta: h.mean_difference,
        baselineIou: iouPair.baselineIou,
        mitigatedIou: iouPair.mitigatedIou,
        iouDelta: iouPair.iouDelta,
        sliceDiceFg: h.slice_dice_fg,
        rawP: h.paired_t_pvalue_raw,
        holmP: h.paired_t_pvalue_holm,
        outcomeLabel: outcome.label,
        nPatients: h.n_patients,
        familyScope: h.correction_family_scope,
      };
    });
  }, [hypotheses, phase5?.arm_metrics, selectedFamilyId, isClaheFamily]);

  const highlighted =
    hypotheses.find((h) => h.condition_id === selectedConditionId) ?? hypotheses[0] ?? null;
  const highlightedIou = highlighted
    ? resolveCanonicalIouPair(phase5?.arm_metrics, selectedFamilyId, highlighted.condition_id)
    : { baselineIou: null, mitigatedIou: null, iouDelta: null };
  const highlightedOutcome = highlighted
    ? formatStatisticalOutcome(highlighted.significance_decision, highlighted.mean_difference, {
        confounded: isClaheFamily,
      })
    : null;

  return (
    <section aria-labelledby="phase5-performance-heading" className="space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-3xl space-y-1.5">
          <h2 id="phase5-performance-heading" className="text-xl font-semibold text-ink">
            Performance Comparison — {familyMeta.shortTitle}
          </h2>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Canonical Phase 5 cohort evaluation reported as{" "}
            <span className="font-medium text-ink">Patient-level pooled Dice (n=15)</span>. Dice
            measures how closely the predicted anatomical region overlaps with the reference
            annotation; neither Dice nor IoU represents clinical diagnostic accuracy.
          </p>
        </div>
        <StatusBadge tone="neutral">
          <span>
            Canonical Cohort (n={highlighted?.n_patients ?? 15}, m={activeFamily?.hypothesis_count_m ?? "—"})
          </span>
        </StatusBadge>
      </div>

      {!phase5?.available || hypotheses.length === 0 ? (
        <div className="rounded-2xl border border-border-subtle/85 bg-surface p-6 text-sm text-ink-secondary">
          Canonical Phase 5 comparison metrics are unavailable in the backend response.
        </div>
      ) : (
        <div className="space-y-6">
          {/* Selected Condition Before-and-After Summary Strip */}
          {highlighted && highlightedOutcome && (
            <div className="rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-6">
              <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                <div className="space-y-1">
                  <div className="text-xs font-medium text-ink-secondary">
                    Selected Canonical Hypothesis ({highlighted.intervention_arm})
                  </div>
                  <div className="text-base font-semibold text-ink">
                    {formatConditionDisplayName(highlighted.condition_id)}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <StatusBadge tone={highlightedOutcome.tone} wrap>
                      <span>{highlightedOutcome.label}</span>
                    </StatusBadge>
                    <span className="text-xs text-ink-secondary">
                      {highlighted.correction_family_scope}
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-6 sm:grid-cols-4">
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      Unmitigated Dice
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-ink tabular-nums">
                      {formatScore(highlighted.mean_baseline_dice, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      Mitigated Dice
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-ink tabular-nums">
                      {formatScore(highlighted.mean_mitigated_dice, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      Dice Difference
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-ink tabular-nums">
                      {formatSignedDelta(highlighted.mean_difference, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-medium text-ink-secondary">
                      {highlightedIou.iouDelta !== null ? "Pooled IoU Change" : "Holm-adj. p"}
                    </div>
                    <div className="mt-1 font-mono text-lg font-semibold text-ink tabular-nums">
                      {highlightedIou.iouDelta !== null
                        ? formatSignedDelta(highlightedIou.iouDelta, 4)
                        : formatPValue(highlighted.paired_t_pvalue_holm)}
                    </div>
                    {highlightedIou.baselineIou !== null && highlightedIou.mitigatedIou !== null && (
                      <div className="font-mono text-[11px] text-ink-secondary tabular-nums">
                        {formatScore(highlightedIou.baselineIou, 4)} →{" "}
                        {formatScore(highlightedIou.mitigatedIou, 4)}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Zero-Based Before vs. After Grouped Bar Chart */}
          <div className="rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-6">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-ink">
                  Unmitigated Baseline vs. {familyMeta.shortTitle} Across Family Conditions
                </h3>
                <p className="mt-0.5 text-xs text-ink-secondary">
                  Patient-level pooled Dice (n=15) · Zero-based Y-axis (0.00–1.00) ·{" "}
                  {activeFamily?.correction_scope}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-xs text-ink-secondary">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-sm bg-slate-400 dark:bg-slate-500"
                    aria-hidden="true"
                  />
                  Unmitigated Baseline
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-sm bg-[var(--accent)]"
                    aria-hidden="true"
                  />
                  {familyMeta.shortTitle}
                </span>
              </div>
            </div>

            <div className="mt-5 h-[270px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  margin={{ top: 8, right: 12, left: 0, bottom: 8 }}
                  barGap={4}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" vertical={false} />
                  <XAxis
                    dataKey="shortLabel"
                    tick={{ fill: "var(--ink-secondary)", fontSize: 11 }}
                    axisLine={{ stroke: "var(--border-subtle)" }}
                    tickLine={false}
                    interval={0}
                    angle={chartData.length > 5 ? -20 : 0}
                    textAnchor={chartData.length > 5 ? "end" : "middle"}
                    height={chartData.length > 5 ? 52 : 30}
                  />
                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tickFormatter={(v: number) => v.toFixed(2)}
                    tick={{ fill: "var(--ink-secondary)", fontSize: 11 }}
                    axisLine={{ stroke: "var(--border-subtle)" }}
                    tickLine={false}
                    width={42}
                  />
                  <Tooltip content={<MitigationChartTooltip />} />
                  <Bar
                    dataKey="baselineDice"
                    name="Unmitigated Baseline"
                    fill="#94a3b8"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={32}
                  />
                  <Bar
                    dataKey="mitigatedDice"
                    name={familyMeta.shortTitle}
                    fill="#14b8a6"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={32}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
