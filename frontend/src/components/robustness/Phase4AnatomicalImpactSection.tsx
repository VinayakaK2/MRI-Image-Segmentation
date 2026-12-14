import type {
  RobustnessFamilyId,
  RobustnessSeverityId,
} from "@/hooks/use-robustness-comparison";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import type { Phase4ConditionRecord, Phase4Payload } from "@/types/api";
import { formatScore, formatSignedDelta } from "@/utils/formatters";

interface Phase4AnatomicalImpactSectionProps {
  phase4: Phase4Payload | null | undefined;
  selectedFamily: RobustnessFamilyId;
  selectedSeverity: RobustnessSeverityId;
  selectedCondition: Phase4ConditionRecord | null;
}

const ANATOMICAL_CLASS_KEYS = [
  { key: "rv", diceField: "dice_rv", iouField: "iou_rv", specId: 1, title: "Right Ventricle (RV)" },
  { key: "myo", diceField: "dice_myo", iouField: "iou_myo", specId: 2, title: "Myocardium (MYO)" },
  { key: "lv", diceField: "dice_lv", iouField: "iou_lv", specId: 3, title: "Left Ventricle (LV)" },
] as const;

const FAMILY_LABELS: Record<RobustnessFamilyId, string> = {
  gaussian_noise: "Gaussian Noise",
  gaussian_blur: "Gaussian Blur",
  contrast_reduction: "Contrast Reduction",
};

/** Section H: Verified Class-Specific Phase 4 Impact across RV, MYO, and LV (Patient-level n=15). */
export function Phase4AnatomicalImpactSection({
  phase4,
  selectedFamily,
  selectedSeverity,
  selectedCondition,
}: Phase4AnatomicalImpactSectionProps) {
  if (!phase4 || !phase4.available) {
    return null;
  }

  const cleanCond = phase4.conditions.find((c) => c.condition_id === "clean_baseline");
  const cleanSummary = cleanCond?.patient_level_summary;
  const selectedSummary = selectedCondition?.patient_level_summary;

  const hasAnyClassMetric = ANATOMICAL_CLASS_KEYS.some(
    (c) => cleanSummary?.[c.diceField]?.mean !== undefined
  );

  return (
    <section
      aria-labelledby="anatomical-impact-heading"
      className="space-y-6 border-t border-border-subtle/80 pt-10"
    >
      <div className="max-w-3xl space-y-1.5">
        <h2 id="anatomical-impact-heading" className="text-xl font-semibold tracking-tight text-ink">
          Anatomical Structure Impact ({FAMILY_LABELS[selectedFamily]} ·{" "}
          <span className="capitalize">{selectedSeverity}</span>)
        </h2>
        <p className="text-sm leading-relaxed text-ink-secondary">
          Verified patient-level pooled class scores (n=15) comparing the clean baseline against the selected condition across Right Ventricle (RV), Myocardium (MYO), and Left Ventricle (LV).
        </p>
      </div>

      {!hasAnyClassMetric ? (
        <div className="rounded-2xl border border-border-subtle/85 bg-surface p-6 text-sm text-ink-secondary">
          Class-specific Phase 4 metrics (RV, MYO, LV) are not included in the current API summary response.
        </div>
      ) : (
        <div className="grid grid-cols-1 divide-y divide-border-subtle/70 rounded-2xl border border-border-subtle/85 bg-surface md:grid-cols-3 md:divide-x md:divide-y-0">
          {ANATOMICAL_CLASS_KEYS.map((cls) => {
            const spec = ANATOMICAL_CLASS_SPEC.find((s) => s.id === cls.specId);
            const cleanDice = cleanSummary?.[cls.diceField]?.mean;
            const corruptDice = selectedSummary?.[cls.diceField]?.mean;
            const diceDelta =
              cleanDice !== undefined && corruptDice !== undefined
                ? corruptDice - cleanDice
                : null;

            const cleanIou = cleanSummary?.[cls.iouField]?.mean;
            const corruptIou = selectedSummary?.[cls.iouField]?.mean;

            return (
              <article key={cls.key} className="space-y-4 p-6">
                <div className="flex items-center gap-2.5">
                  <span
                    className="h-3 w-3 shrink-0 rounded-sm"
                    style={{ backgroundColor: spec?.cssVar }}
                    aria-hidden="true"
                  />
                  <h3 className="text-base font-semibold text-ink">{cls.title}</h3>
                </div>

                <div className="space-y-2">
                  <div className="text-xs text-ink-secondary">Patient-level pooled Dice (n=15)</div>
                  <div className="flex flex-wrap items-baseline gap-2 font-mono text-xl font-semibold text-ink tabular-nums">
                    <span>{formatScore(cleanDice, 4)}</span>
                    <span className="text-ink-secondary">→</span>
                    <span>
                      {corruptDice !== undefined ? formatScore(corruptDice, 4) : "Unavailable"}
                    </span>
                  </div>
                  {diceDelta !== null && (
                    <div className="font-mono text-xs text-ink-secondary">
                      Change vs. clean:{" "}
                      <span className="font-semibold text-ink">
                        {formatSignedDelta(diceDelta, 4)}
                      </span>
                    </div>
                  )}
                </div>

                {cleanIou !== undefined && corruptIou !== undefined && (
                  <div className="border-t border-border-subtle/60 pt-3 font-mono text-xs text-ink-secondary">
                    Pooled IoU: {formatScore(cleanIou, 4)} →{" "}
                    <span className="text-ink">{formatScore(corruptIou, 4)}</span>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
