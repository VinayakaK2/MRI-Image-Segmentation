import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { InfoTooltip } from "@/components/common/InfoTooltip";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { OverviewResponse, Phase4Payload } from "@/types/api";
import {
  findBaselineMetricByAggregation,
  findCanonicalCheckpoint,
  formatConfidenceInterval,
  formatInteger,
  formatScore,
} from "@/utils/formatters";

interface CleanBaselineSectionProps {
  overview: OverviewResponse;
  phase4?: Phase4Payload | null;
}

/** Section 4: Doctor-first Clean-Test Baseline separating patient-level pooled aggregation (n=15) from slice-level mean (n=131). */
export function CleanBaselineSection({ overview, phase4 }: CleanBaselineSectionProps) {
  const [showTechnicalNotes, setShowTechnicalNotes] = useState(false);

  const canonical = findCanonicalCheckpoint(overview.checkpoints);
  const checkpointVerified = Boolean(canonical?.integrity_verified);

  const patientPooled = findBaselineMetricByAggregation(
    overview.baseline_metrics,
    "patient_level_3d_pooled"
  );
  const sliceLevel = findBaselineMetricByAggregation(overview.baseline_metrics, "slice_level");

  const cleanPhase4 = phase4?.available
    ? phase4.conditions.find((c) => c.condition_id === "clean_baseline")
    : undefined;
  const cleanDiceStats = cleanPhase4?.patient_level_summary?.mean_dice_foreground;
  const cleanIouStats = cleanPhase4?.patient_level_summary?.mean_iou_foreground;

  const patientDice =
    checkpointVerified && patientPooled?.mean_dice_foreground != null
      ? formatScore(patientPooled.mean_dice_foreground, 4)
      : "Not verified";
  const patientIou =
    checkpointVerified && patientPooled?.mean_iou_foreground != null
      ? formatScore(patientPooled.mean_iou_foreground, 4)
      : "Not verified";
  const sliceDice =
    checkpointVerified && sliceLevel?.mean_dice_foreground != null
      ? formatScore(sliceLevel.mean_dice_foreground, 4)
      : "Not verified";
  const sliceIou =
    checkpointVerified && sliceLevel?.mean_iou_foreground != null
      ? formatScore(sliceLevel.mean_iou_foreground, 4)
      : "Not verified";

  return (
    <section
      id="clean-test-baseline"
      aria-labelledby="clean-baseline-heading"
      className="scroll-mt-28 space-y-8 border-t border-border-subtle/80 pt-12 sm:pt-14"
    >
      {/* Level 1: Open Editorial Explanation */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="max-w-3xl space-y-2">
          <h2 id="clean-baseline-heading" className="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
            Clean-Test Baseline Benchmark
          </h2>
          <p className="max-w-[66ch] text-sm leading-[1.7] text-ink-secondary">
            Before applying synthetic degradations, the trained model was evaluated on uncorrupted End-Diastole (ED) scans from{" "}
            <span className="font-medium text-ink">{overview.dataset.test_patient_count} held-out patients</span> ({overview.dataset.test_slice_count} total ED slices).{" "}
            <span className="font-medium text-ink">Dice</span> and <span className="font-medium text-ink">IoU</span> quantify spatial boundary overlap (0.0 to 1.0) against reference cardiac contours—they measure contour agreement,{" "}
            <span className="font-semibold text-ink">not</span> clinical diagnostic accuracy.
          </p>
        </div>

        <StatusBadge tone={checkpointVerified ? "success" : "error"}>
          {checkpointVerified ? "Checkpoint Integrity Verified" : "Not verified"}
        </StatusBadge>
      </div>

      {/* Level 2: Single Calm 3-Column Comparison Instrument (instead of stacked cards inside a card) */}
      <div className="grid grid-cols-1 divide-y divide-border-subtle/75 rounded-2xl border border-border-subtle/85 bg-surface lg:grid-cols-3 lg:divide-x lg:divide-y-0">
        {/* Patient-Level Pooled Aggregation */}
        <article className="flex flex-col justify-between space-y-5 p-6 sm:p-7">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-accent">
                Patient-Level Pooled (n={patientPooled?.sample_count ?? overview.dataset.test_patient_count})
              </span>
              <InfoTooltip
                label="About patient-level voxel pooling"
                content="LightweightUNet2D segments individual 2D slices. For patient-level scoring, predicted and reference voxels are pooled across all End-Diastole slices of each patient's ED volume before computing Dice and IoU, then averaged across RV, MYO, and LV (mean ± SD across 15 patients)."
              />
            </div>

            <div className="grid grid-cols-2 gap-6">
              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">Patient-level pooled Dice (n=15)</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {patientDice}
                </div>
                <div className="text-xs text-ink-secondary">
                  {checkpointVerified && patientPooled?.std_dice_foreground != null
                    ? `± ${patientPooled.std_dice_foreground.toFixed(4)} SD`
                    : "RV · MYO · LV mean"}
                </div>
              </div>

              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">Patient-level pooled IoU (n=15)</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {patientIou}
                </div>
                <div className="text-xs text-ink-secondary">
                  {checkpointVerified && cleanIouStats?.std != null
                    ? `± ${cleanIouStats.std.toFixed(4)} SD`
                    : "Jaccard overlap"}
                </div>
              </div>
            </div>
          </div>

          <p className="border-t border-border-subtle/60 pt-3 text-xs leading-relaxed text-ink-secondary">
            Primary cohort unit: {patientPooled?.sample_count ?? 15} independent test patients (voxels pooled per ED volume).
          </p>
        </article>

        {/* Slice-Level Unweighted Mean */}
        <article className="flex flex-col justify-between space-y-5 p-6 sm:p-7">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-ink-secondary">
                Slice-Level Unweighted Mean (n={sliceLevel?.sample_count ?? overview.dataset.test_slice_count})
              </span>
              <InfoTooltip
                label="About slice-level averaging"
                content="Unweighted mean across all 131 individual 2D ED slices. Smaller apical slices have high boundary sensitivity, lowering the slice average relative to patient-level pooled scores. These 131 slices belong to 15 patients (not 131 independent patients)."
              />
            </div>

            <div className="grid grid-cols-2 gap-6">
              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">Slice-level Dice (n=131)</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {sliceDice}
                </div>
                <div className="text-xs text-ink-secondary">Unweighted 2D slice mean</div>
              </div>

              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">Slice-level IoU (n=131)</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {sliceIou}
                </div>
                <div className="text-xs text-ink-secondary">No SD stored in JSON</div>
              </div>
            </div>
          </div>

          <p className="border-t border-border-subtle/60 pt-3 text-xs leading-relaxed text-ink-secondary">
            Correlated 2D slices nested inside {overview.dataset.test_patient_count} patients; never treated as n=131 patients.
          </p>
        </article>

        {/* Manifest-Verified Cohort Scope */}
        <article className="flex flex-col justify-between space-y-5 p-6 sm:p-7">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-ink-secondary">
                Evaluated ACDC Cohort
              </span>
              <InfoTooltip
                label="About evaluated ACDC slices"
                content="acdc_slice_manifest.json lists 131 End-Diastole test slices across 15 held-out patients: 130 slices contain at least one annotated foreground pixel and 1 basal slice (patient001 slice 0) contains background only; all 131 slices are included in evaluation."
              />
            </div>

            <div className="grid grid-cols-2 gap-6">
              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">Held-Out Patients</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {formatInteger(overview.dataset.test_patient_count)}
                </div>
                <div className="text-xs text-ink-secondary">
                  {overview.dataset.total_patients != null
                    ? `of ${overview.dataset.total_patients} total ACDC`
                    : "Strict patient split"}
                </div>
              </div>

              <div className="space-y-1">
                <div className="text-xs text-ink-secondary">ED 2D Slices</div>
                <div className="font-mono text-3xl font-semibold tracking-tight text-ink tabular-nums">
                  {formatInteger(overview.dataset.test_slice_count)}
                </div>
                <div className="text-xs leading-snug text-ink-secondary">
                  {overview.dataset.test_foreground_slice_count != null
                    ? `${overview.dataset.test_foreground_slice_count} slices had at least one annotated foreground pixel · 1 slice was background-only`
                    : "End-Diastole frame01"}
                </div>
              </div>
            </div>
          </div>

          <p className="border-t border-border-subtle/60 pt-3 text-xs leading-relaxed text-ink-secondary">
            Zero train/validation patient overlap; End-Diastole phase only.
          </p>
        </article>
      </div>

      {/* Explicit Distinction Across Three Evaluation Levels (unboxed editorial note) */}
      <p className="max-w-3xl border-l-2 border-border-subtle pl-4 text-xs leading-relaxed text-ink-secondary">
        <span className="font-medium text-ink">Three evaluation levels on this page: </span>
        (1) Patient-level pooled metrics (<span className="font-mono text-ink">n=15</span> patients), (2) Slice-level unweighted averages (<span className="font-mono text-ink">n=131</span> ED slices), and (3) Single-slice visual examples (<span className="font-mono text-ink">patient004, slice 5</span> — single slice only, not cohort performance).
      </p>

      {/* Level 3: Quiet Expandable Per-Class & Formula Breakdown */}
      <div>
        <button
          type="button"
          onClick={() => setShowTechnicalNotes((prev) => !prev)}
          aria-expanded={showTechnicalNotes}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-accent transition-colors hover:text-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showTechnicalNotes ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>Per-Class Overlap Breakdown &amp; Mathematical Definitions</span>
        </button>

        {showTechnicalNotes && (
          <div className="mt-4 grid grid-cols-1 gap-6 rounded-2xl border border-border-subtle/75 bg-surface p-6 text-xs leading-relaxed text-ink-secondary md:grid-cols-3">
            <div className="space-y-1.5">
              <div className="font-medium text-ink">Patient-Level Pooled Aggregation (n=15)</div>
              <p>
                Although LightweightUNet2D segments each 2D slice independently, patient-level evaluation pools TP, predicted, and ground-truth voxels across all ED slices of a patient&apos;s volume (`PatientMetricAccumulator`), macro-averages RV/MYO/LV (excluding Background), and reports cohort mean ± SD (`ddof=1`).
              </p>
              {checkpointVerified && cleanDiceStats && (
                <div className="pt-1 font-mono text-[11px] text-ink">
                  Dice 95% CI: {formatConfidenceInterval(cleanDiceStats.ci_95_lower, cleanDiceStats.ci_95_upper, 4)}
                </div>
              )}
            </div>
            <div className="space-y-1.5">
              <div className="font-medium text-ink">Slice-Level Average (n=131)</div>
              <p>
                Evaluates macro foreground Dice/IoU per 2D slice (`MetricAccumulator`, empty-slice policy: `1.0` if both target &amp; pred empty, `0.0` if only one is empty) across all 131 nested slices (130 with ≥1 foreground pixel + 1 background-only slice at `patient001 slice 0`).
              </p>
            </div>
            <div className="space-y-1.5">
              <div className="font-medium text-ink">Clean Per-Class Dice (Patient Pooled / Slice-Level)</div>
              <div className="font-mono text-xs leading-loose text-ink">
                {checkpointVerified && patientPooled && sliceLevel ? (
                  <>
                    RV: {formatScore(patientPooled.dice_per_class.rv, 4)} / {formatScore(sliceLevel.dice_per_class.rv, 4)}
                    <br />
                    MYO: {formatScore(patientPooled.dice_per_class.myo, 4)} / {formatScore(sliceLevel.dice_per_class.myo, 4)}
                    <br />
                    LV: {formatScore(patientPooled.dice_per_class.lv, 4)} / {formatScore(sliceLevel.dice_per_class.lv, 4)}
                  </>
                ) : (
                  "Not verified"
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
