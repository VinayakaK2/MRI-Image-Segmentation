import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { InfoTooltip } from "@/components/common/InfoTooltip";
import type { OverviewResponse, Phase4Payload } from "@/types/api";
import {
  findBaselineMetricByAggregation,
  findCanonicalCheckpoint,
  formatConfidenceInterval,
  formatInteger,
  formatScore,
} from "@/utils/formatters";

interface BaselineMetricCardsProps {
  overview: OverviewResponse;
  phase4?: Phase4Payload | null;
}

interface MetricCardSpec {
  id: string;
  label: string;
  value: string;
  unit: string;
  aggregationLabel: string;
  context: string;
  tooltip: string;
}

/** Section C: Five baseline metric cards populated strictly from verified backend data. */
export function BaselineMetricCards({ overview, phase4 }: BaselineMetricCardsProps) {
  const [showMethodNotes, setShowMethodNotes] = useState(false);

  const canonical = findCanonicalCheckpoint(overview.checkpoints);
  const checkpointVerified = Boolean(canonical?.integrity_verified);

  const patientPooled = findBaselineMetricByAggregation(
    overview.baseline_metrics,
    "patient_level_3d_pooled"
  );
  const sliceLevel = findBaselineMetricByAggregation(
    overview.baseline_metrics,
    "slice_level"
  );
  const cleanPhase4 = phase4?.available
    ? phase4.conditions.find((c) => c.condition_id === "clean_baseline")
    : undefined;
  const cleanIouStats = cleanPhase4?.patient_level_summary?.mean_iou_foreground;
  const cleanDiceStats = cleanPhase4?.patient_level_summary?.mean_dice_foreground;

  const verifiedDice =
    checkpointVerified && patientPooled?.mean_dice_foreground !== null && patientPooled?.mean_dice_foreground !== undefined
      ? formatScore(patientPooled.mean_dice_foreground, 4)
      : "Not verified";

  const verifiedIou =
    checkpointVerified && patientPooled?.mean_iou_foreground !== null && patientPooled?.mean_iou_foreground !== undefined
      ? formatScore(patientPooled.mean_iou_foreground, 4)
      : "Not verified";

  const cards: MetricCardSpec[] = [
    {
      id: "baseline-dice",
      label: "Baseline Dice",
      value: verifiedDice,
      unit:
        checkpointVerified && patientPooled?.std_dice_foreground != null
          ? `± ${patientPooled.std_dice_foreground.toFixed(4)} SD across ${patientPooled.sample_count} patients`
          : "Macro FG (RV, MYO, LV)",
      aggregationLabel: patientPooled
        ? `Per-patient 3D pooled-voxel FG (n=${patientPooled.sample_count})`
        : "Per-patient 3D pooled-voxel FG",
      context: sliceLevel
        ? `Slice 2D unweighted mean (n=${sliceLevel.sample_count}): ${formatScore(sliceLevel.mean_dice_foreground, 4)}`
        : "Clean held-out test cohort",
      tooltip:
        "Per-patient 3D voxel pooling (PatientMetricAccumulator): sums TP, pred, and GT voxels across all ED slices per patient (n=15), computes 3D Dice per class, macro-averages RV/MYO/LV (excl. BG), and takes mean ± SD (ddof=1). Contrast with Slice 2D unweighted mean across 131 nested slices (0.8297).",
    },
    {
      id: "baseline-iou",
      label: "Baseline IoU",
      value: verifiedIou,
      unit:
        checkpointVerified && cleanIouStats?.std != null
          ? `± ${cleanIouStats.std.toFixed(4)} SD across ${cleanIouStats.n_patients} patients`
          : "Macro FG Jaccard (RV, MYO, LV)",
      aggregationLabel: patientPooled
        ? `Per-patient 3D pooled-voxel FG (n=${patientPooled.sample_count})`
        : "Per-patient 3D pooled-voxel FG",
      context: sliceLevel
        ? `Slice 2D unweighted mean (n=${sliceLevel.sample_count}): ${formatScore(sliceLevel.mean_iou_foreground, 4)}`
        : "Clean held-out test cohort",
      tooltip:
        "Uses the exact same per-patient 3D voxel pooling as Dice: pooled intersection / union per class, macro-averaged across RV, MYO, and LV, reported as cohort mean ± SD (ddof=1) across n=15 patients (Jaccard Index).",
    },
    {
      id: "test-patients",
      label: "Test Patients",
      value: formatInteger(overview.dataset.test_patient_count),
      unit: "Held-out ACDC patients",
      aggregationLabel: "Strict Patient-Level Split",
      context:
        overview.dataset.total_patients != null
          ? `${overview.dataset.test_patient_count} of ${overview.dataset.total_patients} total ACDC patients`
          : "Zero identity overlap with train/val",
      tooltip:
        "Stratified 15% held-out test cohort (3 patients per pathology group: DCM, HCM, MINF, NOR, RV) excluded from training and validation tuning.",
    },
    {
      id: "test-slices",
      label: "Test Slices",
      value: formatInteger(overview.dataset.test_slice_count),
      unit: `${overview.dataset.evaluated_phase} 2D slices`,
      aggregationLabel: "2D Slices (Nested in 15 Patients)",
      context:
        overview.dataset.test_foreground_slice_count != null
          ? `${overview.dataset.test_foreground_slice_count} ≥1 GT fg px · ${
              overview.dataset.test_slice_count - overview.dataset.test_foreground_slice_count
            } BG-only (all ${overview.dataset.test_slice_count} eval)`
          : "Extracted from frame01 volumes",
      tooltip:
        "All 131 End-Diastolic 2D slices across 15 test patients are evaluated. Per acdc_slice_manifest.json, 130 slices contain ≥1 GT foreground pixel (RV/MYO/LV) and 1 slice (patient001 slice 0) is background-only (has_foreground=false). These 131 slices are not 131 independent patients.",
    },
    {
      id: "model-parameters",
      label: "Model Parameters",
      value: formatInteger(overview.model.parameter_count_total),
      unit: `${(overview.model.parameter_count_total / 1_000_000).toFixed(2)}M Float32`,
      aggregationLabel: "LightweightUNet2D",
      context: `${formatInteger(overview.model.parameter_count_trainable)} trainable params`,
      tooltip:
        "Exact parameter count measured from LightweightUNet2D (base_channels=16, depth=4, bilinear upsampling, BatchNorm).",
    },
  ];

  return (
    <section id="baseline-performance" aria-labelledby="baseline-metrics-heading" className="scroll-mt-20">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="baseline-metrics-heading" className="text-[18px] font-semibold text-ink">
            Verified Clean-Test Baseline
          </h2>
          <p className="mt-0.5 text-xs text-ink-secondary">
            Per-patient 3D pooled-voxel macro FG (mean ± SD, n=15) reported separately from unweighted 2D slice averages (n=131 nested slices)
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowMethodNotes((prev) => !prev)}
          aria-expanded={showMethodNotes}
          className="inline-flex items-center gap-1 rounded-lg border border-border-subtle bg-surface px-2.5 py-1 text-xs font-medium text-ink-secondary transition-colors hover:border-accent hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showMethodNotes ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>Metric Definitions</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        {cards.map((card) => (
          <article
            key={card.id}
            className="flex flex-col justify-between rounded-card border border-border-subtle bg-surface p-4"
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-ink-secondary">{card.label}</span>
                <InfoTooltip label={`About ${card.label}`} content={card.tooltip} />
              </div>
              <div className="mt-2 text-2xl font-semibold tracking-tight text-ink tabular-nums">
                {card.value}
              </div>
              <div className="mt-0.5 text-xs text-ink-secondary">{card.unit}</div>
            </div>

            <div className="mt-3.5 border-t border-border-subtle pt-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-accent">
                {card.aggregationLabel}
              </div>
              <div className="mt-1 text-xs text-ink-secondary">{card.context}</div>
            </div>
          </article>
        ))}
      </div>

      {showMethodNotes && (
        <div className="mt-3 rounded-card border border-border-subtle bg-surface p-4 text-xs leading-relaxed text-ink-secondary">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div>
              <div className="font-semibold text-ink">Patient-Level 3D Pooling (n=15)</div>
              <p className="mt-1">
                Sums voxel TP, predicted, and GT counts across each patient&apos;s ED stack, computes 3D Dice/IoU per class, macro-averages RV, MYO, and LV, then takes mean ± SD (ddof=1) across 15 patients.
                {checkpointVerified && cleanDiceStats && (
                  <span className="block font-mono text-[11px] text-ink">
                    Dice 95% CI: {formatConfidenceInterval(cleanDiceStats.ci_95_lower, cleanDiceStats.ci_95_upper, 4)}
                  </span>
                )}
              </p>
            </div>
            <div>
              <div className="font-semibold text-ink">Slice-Level 2D Average (n=131)</div>
              <p className="mt-1">
                Computes foreground macro Dice/IoU (RV, MYO, LV; background excluded) per 2D slice independently (1.0 when both GT &amp; pred lack a class, 0.0 when only one does), then averages across all 131 nested slices without patient grouping. No slice-level SD/CI is stored in canonical artifacts.
              </p>
            </div>
            <div>
              <div className="font-semibold text-ink">Per-Class Clean Means (Patient 3D / Slice 2D)</div>
              <p className="mt-1 font-mono text-[11px] text-ink">
                {patientPooled && sliceLevel ? (
                  <>
                    RV: {formatScore(patientPooled.dice_per_class.rv, 4)} / {formatScore(sliceLevel.dice_per_class.rv, 4)}
                    <br />
                    MYO: {formatScore(patientPooled.dice_per_class.myo, 4)} / {formatScore(sliceLevel.dice_per_class.myo, 4)}
                    <br />
                    LV: {formatScore(patientPooled.dice_per_class.lv, 4)} / {formatScore(sliceLevel.dice_per_class.lv, 4)}
                  </>
                ) : (
                  "Unavailable until overview metadata loads."
                )}
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
