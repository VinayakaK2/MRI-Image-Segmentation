import { useEffect, useState } from "react";
import { GitCompare, Loader2, SlidersHorizontal } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { OverviewMriTile } from "@/components/dashboard/OverviewMriTile";
import { executeSegmentationInference } from "@/services/api/inference";
import type { SegmentResponse } from "@/types/api";
import { formatScore, formatSignedDelta } from "@/utils/formatters";

interface QualityComparisonPanelProps {
  result: SegmentResponse | null;
}

const FAMILY_CLINICAL_CONTEXT: Record<string, string> = {
  clean:
    "Uncorrupted reference input. Choose Gaussian Noise, Gaussian Blur, or Contrast Reduction in the controls above to inspect how image-quality variations affect anatomical contours on this slice.",
  gaussian_noise:
    "Additive noise speckles myocardial and ventricular blood textures. Across the evaluated ACDC cohort, the model remained comparatively stable under these tested noise levels.",
  gaussian_blur:
    "Spatial blurring softens cardiac tissue edges—especially the thin myocardial boundaries—and moderate or severe blurring substantially reduced segmentation overlap across the cohort.",
  contrast_reduction:
    "Contrast attenuation narrows brightness separation between blood cavities and myocardium; severe contrast reduction significantly degraded segmentation overlap across the cohort.",
};

/** Contextual single-slice image-quality inspection and optional side-by-side comparison vs. clean baseline. */
export function QualityComparisonPanel({ result }: QualityComparisonPanelProps) {
  const [cleanBaseline, setCleanBaseline] = useState<SegmentResponse | null>(null);
  const [comparisonKey, setComparisonKey] = useState<string | null>(null);
  const [isLoadingClean, setIsLoadingClean] = useState(false);
  const [cleanError, setCleanError] = useState<string | null>(null);

  const currentResultKey = result
    ? `${result.metadata.patient_id}:${result.metadata.slice_index}:${result.metadata.checkpoint_id}:${result.metadata.applied_corruption.family}:${result.metadata.applied_corruption.severity}:${result.metadata.applied_mitigation.preprocessing_mode}:${result.postprocessing_applied}`
    : null;

  // Discard clean comparison state immediately whenever slice, checkpoint, or degradation changes
  useEffect(() => {
    setCleanBaseline(null);
    setComparisonKey(null);
    setCleanError(null);
    setIsLoadingClean(false);
  }, [currentResultKey]);

  if (!result) {
    return null;
  }

  const corruption = result.metadata.applied_corruption;
  const isDegraded = corruption.family !== "clean";
  const conditionTitle = isDegraded
    ? `${corruption.family.replace(/_/g, " ")} — ${corruption.severity}`
    : "Clean Baseline";
  const paramDetail = isDegraded
    ? `${corruption.parameter_value}${corruption.units === "pixels" ? " px" : ""}`
    : "No perturbation";

  const activeCleanComparison =
    cleanBaseline && comparisonKey === currentResultKey ? cleanBaseline : null;

  const handleLoadCleanComparison = async () => {
    if (!result || isLoadingClean) {
      return;
    }
    const targetKey = currentResultKey;
    setIsLoadingClean(true);
    setCleanError(null);
    try {
      const response = await executeSegmentationInference({
        patient_id: result.metadata.patient_id,
        slice_index: result.metadata.slice_index,
        checkpoint_id: result.metadata.checkpoint_id,
        corruption: { type: "clean" },
        mitigation: {
          clahe: result.metadata.applied_mitigation.clahe,
          median: result.metadata.applied_mitigation.median,
          morphology: result.metadata.applied_mitigation.morphology,
        },
      });
      if (targetKey === currentResultKey) {
        setCleanBaseline(response);
        setComparisonKey(targetKey);
      }
    } catch (err) {
      setCleanError(
        err instanceof Error
          ? err.message
          : "Unable to load clean baseline for side-by-side comparison."
      );
    } finally {
      setIsLoadingClean(false);
    }
  };

  const diceDelta =
    activeCleanComparison?.metrics && result.metrics
      ? result.metrics.mean_dice_foreground - activeCleanComparison.metrics.mean_dice_foreground
      : null;
  const iouDelta =
    activeCleanComparison?.metrics && result.metrics
      ? result.metrics.mean_iou_foreground - activeCleanComparison.metrics.mean_iou_foreground
      : null;

  return (
    <section
      aria-labelledby="quality-variation-heading"
      className="animate-workstation-enter space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="max-w-3xl space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 id="quality-variation-heading" className="text-lg font-semibold text-ink">
              Image-Quality Variation Context
            </h2>
            <StatusBadge tone={isDegraded ? "warning" : "neutral"}>
              <SlidersHorizontal className="h-3 w-3" aria-hidden="true" />
              <span className="capitalize">{conditionTitle}</span>
            </StatusBadge>
            <span className="font-mono text-xs text-ink-secondary">({paramDetail})</span>
          </div>
          <p className="text-xs leading-relaxed text-ink-secondary">
            {FAMILY_CLINICAL_CONTEXT[corruption.family] ?? FAMILY_CLINICAL_CONTEXT.clean}{" "}
            <span className="text-ink">
              Note: Metrics below reflect this single 2D slice only — not 15-patient cohort performance or general real-world scanner robustness.
            </span>
          </p>
        </div>

        {isDegraded && !activeCleanComparison && (
          <button
            type="button"
            disabled={isLoadingClean}
            onClick={() => void handleLoadCleanComparison()}
            className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-border-subtle bg-surface-secondary/50 px-3.5 py-2 text-xs font-medium text-ink transition-colors hover:border-accent hover:text-accent disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {isLoadingClean ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <GitCompare className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>{isLoadingClean ? "Loading Clean Slice…" : "Compare With Clean Baseline"}</span>
          </button>
        )}
      </div>

      {cleanError && (
        <div role="alert" className="rounded-xl bg-[var(--status-error-bg)] px-4 py-2.5 text-xs text-status-error">
          {cleanError}
        </div>
      )}

      {activeCleanComparison && (
        <div className="space-y-4 border-t border-border-subtle/70 pt-5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-ink">
              Side-by-Side Single-Slice Comparison ({result.metadata.patient_id} · Slice {result.metadata.slice_index})
            </span>
            {diceDelta !== null && iouDelta !== null ? (
              <span className="font-mono text-ink">
                Single-Slice Dice Δ: <strong className="text-ink">{formatSignedDelta(diceDelta, 4)}</strong> · IoU Δ:{" "}
                <strong className="text-ink">{formatSignedDelta(iouDelta, 4)}</strong>
              </span>
            ) : (
              <span className="text-ink-secondary">
                Ground truth unavailable — numerical Dice/IoU change not computed
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <OverviewMriTile
              title="Clean Input + Prediction"
              badgeText={
                activeCleanComparison.metrics
                  ? `Slice Dice ${formatScore(activeCleanComparison.metrics.mean_dice_foreground, 4)}`
                  : "No GT"
              }
              mode="overlay"
              size="lg"
              width={activeCleanComparison.input_preview_model_space.width}
              height={activeCleanComparison.input_preview_model_space.height}
              mriBase64={activeCleanComparison.input_preview_model_space.png_base64}
              maskBase64={activeCleanComparison.model_space_mask.data_base64}
              subtitle={
                activeCleanComparison.metrics
                  ? `RV ${formatScore(activeCleanComparison.metrics.dice_per_class.rv, 3)} · MYO ${formatScore(
                      activeCleanComparison.metrics.dice_per_class.myo,
                      3
                    )} · LV ${formatScore(activeCleanComparison.metrics.dice_per_class.lv, 3)}`
                  : "Clean baseline predicted contours on this slice."
              }
            />

            <OverviewMriTile
              title={`${corruption.severity.charAt(0).toUpperCase() + corruption.severity.slice(1)} ${corruption.family.replace(/_/g, " ")} + Prediction`}
              badgeText={
                result.metrics
                  ? `Slice Dice ${formatScore(result.metrics.mean_dice_foreground, 4)}`
                  : "No GT"
              }
              mode="overlay"
              size="lg"
              width={result.input_preview_model_space.width}
              height={result.input_preview_model_space.height}
              mriBase64={result.input_preview_model_space.png_base64}
              maskBase64={result.model_space_mask.data_base64}
              subtitle={
                result.metrics
                  ? `RV ${formatScore(result.metrics.dice_per_class.rv, 3)} · MYO ${formatScore(
                      result.metrics.dice_per_class.myo,
                      3
                    )} · LV ${formatScore(result.metrics.dice_per_class.lv, 3)}`
                  : "Corrupted condition predicted contours on this slice."
              }
            />
          </div>
        </div>
      )}
    </section>
  );
}
