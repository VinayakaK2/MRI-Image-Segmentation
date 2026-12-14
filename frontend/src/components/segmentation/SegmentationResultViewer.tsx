import { AlertTriangle } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  MedicalImageViewer,
  type ViewerRenderMode,
} from "@/components/segmentation/MedicalImageViewer";
import type { SelectedSlicePreview, SegmentResponse } from "@/types/api";
import type { ClassVisibilityMap } from "@/utils/mask-canvas";

export type CoordinateSpaceOption = "display_space" | "model_space";
export type MaskSourceStageOption = "final" | "raw";

interface SegmentationResultViewerProps {
  slicePreview: SelectedSlicePreview | null;
  isLoadingPreview: boolean;
  result: SegmentResponse | null;
  mode: ViewerRenderMode;
  onChangeMode: (mode: ViewerRenderMode) => void;
  space: CoordinateSpaceOption;
  onChangeSpace: (space: CoordinateSpaceOption) => void;
  maskSourceStage: MaskSourceStageOption;
  onChangeMaskSourceStage: (stage: MaskSourceStageOption) => void;
  opacity: number;
  onChangeOpacity: (opacity: number) => void;
  classVisibility: ClassVisibilityMap;
  onToggleClass: (classId: 0 | 1 | 2 | 3) => void;
}

const VIEW_MODES: Array<{
  id: ViewerRenderMode;
  label: string;
  requiresResult?: boolean;
  requiresGt?: boolean;
}> = [
  { id: "original", label: "Original MRI" },
  { id: "overlay", label: "Overlay", requiresResult: true },
  { id: "mask", label: "Predicted Mask", requiresResult: true },
  { id: "classwise", label: "Class-Wise Mask", requiresResult: true },
  { id: "ground_truth", label: "Ground Truth", requiresGt: true },
  { id: "pred_vs_gt", label: "Pred vs GT", requiresResult: true, requiresGt: true },
  { id: "difference", label: "Difference View", requiresResult: true, requiresGt: true },
];

/** Multi-mode synchronized viewer orchestrator enforcing strict spatial space & GT alignment. */
export function SegmentationResultViewer({
  slicePreview,
  isLoadingPreview,
  result,
  mode,
  onChangeMode,
  space,
  onChangeSpace,
  maskSourceStage,
  onChangeMaskSourceStage,
  opacity,
  onChangeOpacity,
  classVisibility,
  onToggleClass,
}: SegmentationResultViewerProps) {
  const gtAvailable = Boolean(
    result ? result.ground_truth_available : slicePreview?.ground_truth_available
  );

  // Side-by-side comparison & pixel diff strictly require aligned 256x256 model_space
  const requiresAlignedModelSpace =
    mode === "pred_vs_gt" || mode === "difference" || (result !== null && mode === "ground_truth");
  const effectiveSpace: CoordinateSpaceOption =
    result === null
      ? "display_space"
      : requiresAlignedModelSpace
        ? "model_space"
        : space;

  // Determine active MRI grayscale source matching effectiveSpace
  const activeMriPayload = result
    ? effectiveSpace === "model_space"
      ? {
          width: result.input_preview_model_space.width,
          height: result.input_preview_model_space.height,
          base64: result.input_preview_model_space.png_base64,
        }
      : {
          width: result.input_preview_display_space.width,
          height: result.input_preview_display_space.height,
          base64: result.input_preview_display_space.png_base64,
        }
    : slicePreview
      ? {
          width: slicePreview.width,
          height: slicePreview.height,
          base64: slicePreview.original_png_base64,
        }
      : null;

  // Determine active prediction mask (Stage 3 Raw vs Stage 4 Post-Processed, matching effectiveSpace)
  const activePredMaskBase64 = result
    ? effectiveSpace === "model_space"
      ? maskSourceStage === "raw"
        ? result.raw_model_space_mask.data_base64
        : result.model_space_mask.data_base64
      : maskSourceStage === "raw"
        ? result.raw_display_space_mask.data_base64
        : result.display_space_mask.data_base64
    : null;

  const activeGtMaskBase64 = result
    ? result.ground_truth_model_space_mask?.data_base64 ?? null
    : slicePreview?.ground_truth_display_space_mask?.data_base64 ?? null;

  const spaceBadgeText =
    effectiveSpace === "model_space"
      ? "Model Space (256×256)"
      : activeMriPayload
        ? `Display Space (${activeMriPayload.height}×${activeMriPayload.width})`
        : "Display Space";

  const caption = result
    ? result.geometry.orientation_note
    : slicePreview
      ? `${slicePreview.display_mapping_note} ${slicePreview.orientation_note}`
      : "Select a patient and ED slice to inspect the authentic source MRI.";

  return (
    <section
      aria-labelledby="mri-viewer-heading"
      className="space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      {/* Clean Header & Result Stage/Coordinate Toggles */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <h2 id="mri-viewer-heading" className="text-lg font-semibold text-ink">
            Interactive MRI &amp; Segmentation Viewer
          </h2>
          <p className="text-xs text-ink-secondary">
            {result
              ? `Inspecting ${result.metadata.patient_id} · Slice ${result.metadata.slice_index} (${result.metadata.pathology_group}) · ${
                  maskSourceStage === "raw"
                    ? "Raw Model Prediction"
                    : result.postprocessing_applied
                      ? "Post-Processed Prediction"
                      : "Final Prediction"
                }`
              : slicePreview
                ? `Loaded ${slicePreview.patient_id} · Slice ${slicePreview.slice_index} (${slicePreview.height}×${slicePreview.width}) — click Run Segmentation above to generate cardiac contours`
                : "Select an ACDC test patient and slice to begin inspection"}
          </p>
        </div>

        {/* Raw vs Post-Processed + Coordinate Space Toggles when inference result is loaded */}
        {result && (
          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <div
              role="group"
              aria-label="Prediction stage selector"
              className="inline-flex rounded-xl border border-border-subtle bg-surface-secondary/70 p-0.5"
            >
              <button
                type="button"
                aria-pressed={maskSourceStage === "final"}
                onClick={() => onChangeMaskSourceStage("final")}
                className={`rounded-[9px] px-3 py-1 text-xs font-medium transition-colors ${
                  maskSourceStage === "final"
                    ? "bg-surface text-ink shadow-sm"
                    : "text-ink-secondary hover:text-ink"
                }`}
              >
                {result.postprocessing_applied ? "Post-Processed" : "Final (Unmodified)"}
              </button>
              <button
                type="button"
                aria-pressed={maskSourceStage === "raw"}
                onClick={() => onChangeMaskSourceStage("raw")}
                className={`rounded-[9px] px-3 py-1 text-xs font-medium transition-colors ${
                  maskSourceStage === "raw"
                    ? "bg-surface text-ink shadow-sm"
                    : "text-ink-secondary hover:text-ink"
                }`}
              >
                Raw Argmax
              </button>
            </div>

            {!requiresAlignedModelSpace && (
              <div
                role="group"
                aria-label="Coordinate space selector"
                className="inline-flex rounded-xl border border-border-subtle bg-surface-secondary/70 p-0.5"
              >
                <button
                  type="button"
                  aria-pressed={effectiveSpace === "display_space"}
                  onClick={() => onChangeSpace("display_space")}
                  className={`rounded-[9px] px-3 py-1 text-xs font-medium transition-colors ${
                    effectiveSpace === "display_space"
                      ? "bg-surface text-ink shadow-sm"
                      : "text-ink-secondary hover:text-ink"
                  }`}
                >
                  Original ({result.geometry.original_height}×{result.geometry.original_width})
                </button>
                <button
                  type="button"
                  aria-pressed={effectiveSpace === "model_space"}
                  onClick={() => onChangeSpace("model_space")}
                  className={`rounded-[9px] px-3 py-1 text-xs font-medium transition-colors ${
                    effectiveSpace === "model_space"
                      ? "bg-surface text-ink shadow-sm"
                      : "text-ink-secondary hover:text-ink"
                  }`}
                >
                  Model (256×256)
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* View Mode Pills */}
      <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="Viewer display modes">
        {VIEW_MODES.map((item) => {
          const disabled =
            (item.requiresResult && !result) || (item.requiresGt && !gtAvailable);
          const active = mode === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              disabled={disabled}
              onClick={() => !disabled && onChangeMode(item.id)}
              title={
                disabled
                  ? item.requiresGt && !gtAvailable
                    ? "Reference ground truth unavailable for this slice"
                    : "Run segmentation to inspect this mode"
                  : item.label
              }
              className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                active
                  ? "border-accent bg-accent-subtle text-accent"
                  : "border-border-subtle bg-surface-secondary/35 text-ink hover:border-accent/60"
              } disabled:cursor-not-allowed disabled:opacity-55`}
            >
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Cropping / Alignment Geometry Warning */}
      {result?.geometry.was_cropped && effectiveSpace === "display_space" && (
        <div className="flex items-start gap-2.5 rounded-xl border border-border-subtle bg-[var(--status-warning-bg)] px-4 py-2.5 text-xs text-status-warning">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            This slice ({result.geometry.original_height}×{result.geometry.original_width}) exceeded 256×256 and was center-cropped for inference. Peripheral cropped borders remain Background (0) in restored display space.
          </span>
        </div>
      )}

      {/* Main Reusable Viewer */}
      {activeMriPayload ? (
        <MedicalImageViewer
          mode={mode}
          width={activeMriPayload.width}
          height={activeMriPayload.height}
          mriBase64={activeMriPayload.base64}
          maskBase64={activePredMaskBase64}
          groundTruthMaskBase64={activeGtMaskBase64}
          opacity={opacity}
          classVisibility={classVisibility}
          spaceLabel={spaceBadgeText}
          caption={caption}
          isLoading={isLoadingPreview}
          onOpacityChange={onChangeOpacity}
          onToggleClass={onToggleClass}
        />
      ) : (
        <div className="flex h-[340px] items-center justify-center rounded-2xl border border-border-subtle bg-[var(--mri-canvas-bg)] p-6 text-sm text-slate-400">
          {isLoadingPreview ? "Loading source MRI slice…" : "Select an ACDC test patient and slice to display."}
        </div>
      )}

      {!result && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-secondary">
          <span>
            {gtAvailable
              ? "Reference ground truth is available — switch to the Ground Truth tab above to inspect expert contours before running segmentation."
              : "Reference ground truth is unavailable for this slice."}
          </span>
          <StatusBadge tone="neutral">Pre-Inference</StatusBadge>
        </div>
      )}
    </section>
  );
}
