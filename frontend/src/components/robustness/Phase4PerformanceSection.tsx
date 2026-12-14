import { EmptyStatePanel } from "@/components/common/StateMessage";
import { StatusBadge } from "@/components/common/StatusBadge";
import { PerformanceComparisonChart } from "@/components/dashboard/PerformanceComparisonChart";
import type {
  RobustnessFamilyId,
  RobustnessSeverityId,
} from "@/hooks/use-robustness-comparison";
import type { Phase4Payload } from "@/types/api";
import { formatScore, formatSignedDelta, formatStatisticalOutcome } from "@/utils/formatters";

interface Phase4PerformanceSectionProps {
  phase4: Phase4Payload | null | undefined;
  selectedFamily: RobustnessFamilyId;
  selectedSeverity: RobustnessSeverityId;
}

const FAMILY_LABELS: Record<RobustnessFamilyId, string> = {
  gaussian_noise: "Gaussian Noise",
  gaussian_blur: "Gaussian Blur",
  contrast_reduction: "Contrast Reduction",
};

/** Section G: Canonical Phase 4 Cohort Performance Impact (Patient-level pooled n=15). */
export function Phase4PerformanceSection({
  phase4,
  selectedFamily,
  selectedSeverity,
}: Phase4PerformanceSectionProps) {
  if (!phase4 || !phase4.available || phase4.conditions.length === 0) {
    return (
      <section aria-labelledby="phase4-perf-heading">
        <h2 id="phase4-perf-heading" className="mb-3 text-lg font-semibold text-ink">
          Cohort Performance Impact (Phase 4 Canonical Results)
        </h2>
        <EmptyStatePanel
          title="Canonical Phase 4 performance artifacts unavailable"
          message={phase4?.error ?? "Phase 4 condition metrics could not be loaded."}
        />
      </section>
    );
  }

  const cleanCond = phase4.conditions.find((c) => c.condition_id === "clean_baseline");
  const cleanDice = cleanCond?.patient_level_summary?.mean_dice_foreground?.mean;
  const cleanIou = cleanCond?.patient_level_summary?.mean_iou_foreground?.mean;

  const familyConditions = phase4.conditions.filter((c) => c.family === selectedFamily);

  return (
    <section
      aria-labelledby="phase4-perf-heading"
      className="space-y-8 border-t border-border-subtle/80 pt-10"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-3xl space-y-2">
          <h2 id="phase4-perf-heading" className="text-xl font-semibold tracking-tight text-ink">
            Cohort Performance Impact ({FAMILY_LABELS[selectedFamily]})
          </h2>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Canonical Phase 4 evaluation across the held-out cohort reported as{" "}
            <span className="font-medium text-ink">Patient-level pooled Dice (n=15)</span> — distinct from the exploratory single-slice inference shown above. Dice measures how closely the predicted anatomical region overlaps with the reference annotation, while IoU measures intersection relative to combined area; neither metric represents clinical diagnostic accuracy.
          </p>
        </div>

        <StatusBadge tone="neutral">Canonical Cohort (n={phase4.n_patients ?? 15})</StatusBadge>
      </div>

      {/* Selected Family Severity Progression vs Clean Baseline (Single Calm Divided Surface) */}
      <div className="grid grid-cols-1 divide-y divide-border-subtle/70 rounded-2xl border border-border-subtle/85 bg-surface md:grid-cols-4 md:divide-x md:divide-y-0">
        {/* Clean Reference Column */}
        <div className="space-y-2 p-5 sm:p-6">
          <div className="text-xs font-medium text-accent">Clean Baseline</div>
          <div className="font-mono text-2xl font-semibold text-ink tabular-nums">
            {formatScore(cleanDice, 4)}
          </div>
          <div className="text-xs text-ink-secondary">
            Patient-level pooled Dice (n=15)
          </div>
          {cleanIou !== undefined && (
            <div className="font-mono text-xs text-ink-secondary">
              Pooled IoU: {formatScore(cleanIou, 4)}
            </div>
          )}
        </div>

        {/* Mild / Moderate / Severe Columns for Active Family */}
        {(["mild", "moderate", "severe"] as RobustnessSeverityId[]).map((sev) => {
          const cond = familyConditions.find((c) => c.severity === sev);
          const isSelected = selectedSeverity === sev;
          const dice = cond?.patient_level_summary?.mean_dice_foreground?.mean;
          const iou = cond?.patient_level_summary?.mean_iou_foreground?.mean;
          const comp = cond?.statistical_comparison_vs_clean;
          const outcome = comp
            ? formatStatisticalOutcome(comp.significance_decision, comp.mean_difference)
            : null;

          return (
            <div
              key={sev}
              className={`space-y-2 p-5 sm:p-6 ${
                isSelected ? "bg-accent-subtle/20" : ""
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium capitalize text-ink">
                  {sev}
                </span>
                {isSelected && <StatusBadge tone="accent">Selected</StatusBadge>}
              </div>

              {cond ? (
                <>
                  <div className="font-mono text-2xl font-semibold text-ink tabular-nums">
                    {formatScore(dice, 4)}
                  </div>
                  <div className="font-mono text-xs text-ink-secondary">
                    Diff vs. clean:{" "}
                    <span className="text-ink">
                      {comp ? formatSignedDelta(comp.mean_difference, 4) : "—"}
                    </span>
                  </div>
                  {iou !== undefined && (
                    <div className="font-mono text-xs text-ink-secondary">
                      Pooled IoU: {formatScore(iou, 4)}
                    </div>
                  )}
                  {outcome && (
                    <div className="pt-1">
                      <StatusBadge tone={outcome.tone} wrap>
                        {outcome.shortLabel}
                      </StatusBadge>
                    </div>
                  )}
                </>
              ) : (
                <div className="text-xs text-ink-secondary">Condition unavailable</div>
              )}
            </div>
          );
        })}
      </div>

      {/* Zero-Based Full Phase 4 Chart (Clean + All 9 Conditions) */}
      <PerformanceComparisonChart phase4={phase4} />
    </section>
  );
}
