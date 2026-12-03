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
      className="scroll-mt-20 space-y-4 rounded-card border border-border-subtle bg-surface p-5"
    >
      {/* Level 1: Anatomical explanation without treating Dice as diagnostic accuracy */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="max-w-3xl">
          <h2 id="clean-baseline-heading" className="text-[18px] font-semibold text-ink">
            Clean-Test Baseline Benchmark
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
            Before introducing any synthetic degradation, the trained model was evaluated on uncorrupted End-Diastole (ED) scans from{" "}
            <strong className="text-ink">{overview.dataset.test_patient_count} held-out patients</strong> ({overview.dataset.test_slice_count} total ED slices).{" "}
            <strong className="text-ink">Dice</strong> and <strong className="text-ink">IoU</strong> measure spatial boundary overlap (0.0 to 1.0) against reference cardiac contours—they measure contour agreement,{" "}
            <strong className="text-ink">not</strong> clinical diagnostic accuracy.
          </p>
        </div>

        <StatusBadge tone={checkpointVerified ? "success" : "error"}>
          {checkpointVerified ? "Checkpoint Integrity Verified" : "Not verified"}
        </StatusBadge>
      </div>

      {/* Level 2: Explicitly separated Patient-Level (n=15) vs Slice-Level (n=131) & Cohort Scope */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Patient-Level Pooled Aggregation */}
        <article className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-4 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-accent">
              Patient-Level Pooled (n={patientPooled?.sample_count ?? overview.dataset.test_patient_count})
            </span>
            <InfoTooltip
              label="About patient-level voxel pooling"
              content="LightweightUNet2D segments individual 2D slices. For patient-level scoring, predicted and reference voxels are pooled across all End-Diastole slices of each patient's ED volume before computing Dice and IoU, then averaged across RV, MYO, and LV (mean ± SD across 15 patients)."
            />
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <div className="text-[11px] text-ink-secondary">Patient-level pooled Dice (n=15)</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {patientDice}
              </div>
              <div className="text-[11px] text-ink-secondary">
                {checkpointVerified && patientPooled?.std_dice_foreground != null
                  ? `± ${patientPooled.std_dice_foreground.toFixed(4)} SD`
                  : "RV · MYO · LV mean"}
              </div>
            </div>

            <div>
              <div className="text-[11px] text-ink-secondary">Patient-level pooled IoU (n=15)</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {patientIou}
              </div>
              <div className="text-[11px] text-ink-secondary">
                {checkpointVerified && cleanIouStats?.std != null
                  ? `± ${cleanIouStats.std.toFixed(4)} SD`
                  : "Jaccard overlap"}
              </div>
            </div>
          </div>

          <p className="border-t border-border-subtle pt-2 text-[11px] text-ink-secondary">
            Primary cohort unit: {patientPooled?.sample_count ?? 15} independent test patients (voxels pooled per ED volume).
          </p>
        </article>

        {/* Slice-Level Unweighted Mean */}
        <article className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-4 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
              Slice-Level Unweighted Mean (n={sliceLevel?.sample_count ?? overview.dataset.test_slice_count})
            </span>
            <InfoTooltip
              label="About slice-level averaging"
              content="Unweighted mean across all 131 individual 2D ED slices. Smaller apical slices have high boundary sensitivity, lowering the slice average relative to patient-level pooled scores. These 131 slices belong to 15 patients (not 131 independent patients)."
            />
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <div className="text-[11px] text-ink-secondary">Slice-level Dice (n=131)</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {sliceDice}
              </div>
              <div className="text-[11px] text-ink-secondary">Unweighted 2D slice mean</div>
            </div>

            <div>
              <div className="text-[11px] text-ink-secondary">Slice-level IoU (n=131)</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {sliceIou}
              </div>
              <div className="text-[11px] text-ink-secondary">No SD stored in JSON</div>
            </div>
          </div>

          <p className="border-t border-border-subtle pt-2 text-[11px] text-ink-secondary">
            Correlated 2D slices nested inside {overview.dataset.test_patient_count} patients; never treated as n=131 patients.
          </p>
        </article>

        {/* Manifest-Verified Cohort Scope */}
        <article className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-4 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
              Evaluated ACDC Cohort
            </span>
            <InfoTooltip
              label="About evaluated ACDC slices"
              content="acdc_slice_manifest.json lists 131 End-Diastole test slices across 15 held-out patients: 130 slices contain at least one annotated foreground pixel and 1 basal slice (patient001 slice 0) contains background only; all 131 slices are included in evaluation."
            />
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <div className="text-[11px] text-ink-secondary">Held-Out Patients</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatInteger(overview.dataset.test_patient_count)}
              </div>
              <div className="text-[11px] text-ink-secondary">
                {overview.dataset.total_patients != null
                  ? `of ${overview.dataset.total_patients} total ACDC`
                  : "Strict patient split"}
              </div>
            </div>

            <div>
              <div className="text-[11px] text-ink-secondary">ED 2D Slices</div>
              <div className="mt-0.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatInteger(overview.dataset.test_slice_count)}
              </div>
              <div className="text-[11px] text-ink-secondary">
                {overview.dataset.test_foreground_slice_count != null
                  ? `${overview.dataset.test_foreground_slice_count} slices had at least one annotated foreground pixel · 1 slice was background-only`
                  : "End-Diastole frame01"}
              </div>
            </div>
          </div>

          <p className="border-t border-border-subtle pt-2 text-[11px] text-ink-secondary">
            Zero train/validation patient overlap; End-Diastole phase only.
          </p>
        </article>
      </div>

      {/* Explicit Distinction Across Three Evaluation Levels */}
      <p className="rounded-xl border border-border-subtle bg-surface-secondary/25 px-3.5 py-2 text-[11px] text-ink-secondary">
        <strong className="text-ink">Three evaluation levels on this page: </strong>
        (1) Patient-level pooled metrics (<span className="font-mono">n=15</span> patients), (2) Slice-level unweighted averages (<span className="font-mono">n=131</span> ED slices), and (3) Single-slice visual examples (<span className="font-mono">patient004, slice 5</span> — single slice only, not cohort performance).
      </p>

      {/* Level 3: Expandable Per-Class & Formula Breakdown */}
      <div className="border-t border-border-subtle pt-2.5">
        <button
          type="button"
          onClick={() => setShowTechnicalNotes((prev) => !prev)}
          aria-expanded={showTechnicalNotes}
          className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showTechnicalNotes ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>Per-Class Overlap Breakdown &amp; Mathematical Definitions</span>
        </button>

        {showTechnicalNotes && (
          <div className="mt-3 grid grid-cols-1 gap-3 rounded-xl border border-border-subtle bg-surface-secondary/35 p-3.5 text-xs text-ink-secondary md:grid-cols-3">
            <div>
              <div className="font-semibold text-ink">Patient-Level Pooled Aggregation (n=15)</div>
              <p className="mt-1 leading-relaxed">
                Although LightweightUNet2D segments each 2D slice independently, patient-level evaluation pools TP, predicted, and ground-truth voxels across all ED slices of a patient&apos;s volume (`PatientMetricAccumulator`), macro-averages RV/MYO/LV (excluding Background), and reports cohort mean ± SD (`ddof=1`).
              </p>
              {checkpointVerified && cleanDiceStats && (
                <div className="mt-1 font-mono text-[11px] text-ink">
                  Dice 95% CI: {formatConfidenceInterval(cleanDiceStats.ci_95_lower, cleanDiceStats.ci_95_upper, 4)}
                </div>
              )}
            </div>
            <div>
              <div className="font-semibold text-ink">Slice-Level Average (n=131)</div>
              <p className="mt-1 leading-relaxed">
                Evaluates macro foreground Dice/IoU per 2D slice (`MetricAccumulator`, empty-slice policy: `1.0` if both target &amp; pred empty, `0.0` if only one is empty) across all 131 nested slices (130 with ≥1 foreground pixel + 1 background-only slice at `patient001 slice 0`).
              </p>
            </div>
            <div>
              <div className="font-semibold text-ink">Clean Per-Class Dice (Patient Pooled / Slice-Level)</div>
              <div className="mt-1 font-mono text-[11px] leading-relaxed text-ink">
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
