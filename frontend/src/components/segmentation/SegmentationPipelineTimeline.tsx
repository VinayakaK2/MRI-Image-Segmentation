import { useEffect, useRef, useState } from "react";
import { ArrowRight, CheckCircle2 } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { SegmentResponse } from "@/types/api";
import {
  DEFAULT_CLASS_VISIBILITY,
  extractMaskLabels,
  loadBase64Png,
  renderMedicalCanvas,
} from "@/utils/mask-canvas";

interface SegmentationPipelineTimelineProps {
  result: SegmentResponse;
  onInspectStageMode?: (
    mode: "original" | "mask" | "overlay",
    useRawMask?: boolean,
    space?: "display_space" | "model_space"
  ) => void;
}

interface StageCardThumbnailProps {
  title: string;
  width: number;
  height: number;
  mriBase64?: string | null;
  maskBase64?: string | null;
  mode: "mri" | "mask" | "overlay";
}

function StageCardThumbnail({
  title,
  width,
  height,
  mriBase64 = null,
  maskBase64 = null,
  mode,
}: StageCardThumbnailProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    async function paint() {
      try {
        const [mriImg, maskImg] = await Promise.all([
          mriBase64 ? loadBase64Png(mriBase64, controller.signal) : Promise.resolve(null),
          maskBase64 ? loadBase64Png(maskBase64, controller.signal) : Promise.resolve(null),
        ]);
        if (!active || !canvasRef.current) {
          return;
        }
        const mask = maskImg ? extractMaskLabels(maskImg, width, height) : null;
        renderMedicalCanvas(canvasRef.current, {
          width,
          height,
          backgroundImage: mriImg,
          primaryMask: mask,
          mode,
          opacity: 0.72,
          visibility: DEFAULT_CLASS_VISIBILITY,
        });
      } catch {
        // Ignore aborted thumbnail loads on fast selection changes
      }
    }
    void paint();
    return () => {
      active = false;
      controller.abort();
    };
  }, [width, height, mriBase64, maskBase64, mode]);

  return (
    <div className="flex h-36 items-center justify-center overflow-hidden rounded-xl bg-[var(--mri-canvas-bg)] p-2">
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        aria-label={title}
        className="h-full max-h-full max-w-full object-contain"
        style={{ aspectRatio: `${width} / ${height}` }}
      />
    </div>
  );
}

/** 5-stage visual pipeline timeline separating original MRI, prepared input, raw mask, morphology, and overlay. */
export function SegmentationPipelineTimeline({
  result,
  onInspectStageMode,
}: SegmentationPipelineTimelineProps) {
  const [selectedStageIdx, setSelectedStageIdx] = useState(0);

  const stages = [
    {
      id: "stage-1",
      step: "Stage 1",
      name: "Original MRI",
      explanation: `Original short-axis End-Diastole frame (${result.geometry.original_height}×${result.geometry.original_width})`,
      dims: `${result.geometry.original_width} × ${result.geometry.original_height}`,
      sourceBadge: "Original Display Space",
      mode: "mri" as const,
      width: result.input_preview_display_space.width,
      height: result.input_preview_display_space.height,
      mriBase64: result.input_preview_display_space.png_base64,
      maskBase64: null,
      onOpen: () => onInspectStageMode?.("original", false, "display_space"),
    },
    {
      id: "stage-2",
      step: "Stage 2",
      name: "Prepared Input",
      explanation: `Standardized ${result.geometry.model_width}×${result.geometry.model_height} normalized slice sent to model`,
      dims: `${result.input_preview_model_space.width} × ${result.input_preview_model_space.height}`,
      sourceBadge: "Model Input Space",
      mode: "mri" as const,
      width: result.input_preview_model_space.width,
      height: result.input_preview_model_space.height,
      mriBase64: result.input_preview_model_space.png_base64,
      maskBase64: null,
      onOpen: undefined,
    },
    {
      id: "stage-3",
      step: "Stage 3",
      name: "Raw Prediction",
      explanation: "Initial discrete anatomical mask before optional cleanup (no probability map)",
      dims: `${result.raw_model_space_mask.width} × ${result.raw_model_space_mask.height}`,
      sourceBadge: "Raw Model Output",
      mode: "mask" as const,
      width: result.raw_model_space_mask.width,
      height: result.raw_model_space_mask.height,
      mriBase64: null,
      maskBase64: result.raw_model_space_mask.data_base64,
      onOpen: () => onInspectStageMode?.("mask", true, "model_space"),
    },
    {
      id: "stage-4",
      step: "Stage 4",
      name: "Post-Processed",
      explanation: result.postprocessing_applied
        ? "Cleaned contour mask after component pruning & tiny hole fill"
        : "No cleanup applied — identical to Stage 3 raw prediction",
      dims: `${result.model_space_mask.width} × ${result.model_space_mask.height}`,
      sourceBadge: result.postprocessing_applied ? "Morphology Applied" : "Unmodified (Raw)",
      mode: "mask" as const,
      width: result.model_space_mask.width,
      height: result.model_space_mask.height,
      mriBase64: null,
      maskBase64: result.model_space_mask.data_base64,
      onOpen: () => onInspectStageMode?.("mask", false, "model_space"),
    },
    {
      id: "stage-5",
      step: "Stage 5",
      name: "Final Overlay",
      explanation: "Final anatomical labels overlaid transparently atop the Original MRI",
      dims: `${result.geometry.original_width} × ${result.geometry.original_height}`,
      sourceBadge: "Visual Review Overlay",
      mode: "overlay" as const,
      width: result.input_preview_display_space.width,
      height: result.input_preview_display_space.height,
      mriBase64: result.input_preview_display_space.png_base64,
      maskBase64: result.display_space_mask.data_base64,
      onOpen: () => onInspectStageMode?.("overlay", false, "display_space"),
    },
  ];

  const activeStage = stages[selectedStageIdx] ?? stages[0];

  return (
    <section
      aria-labelledby="pipeline-timeline-heading"
      className="animate-workstation-enter space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <h2 id="pipeline-timeline-heading" className="text-lg font-semibold text-ink">
            5-Stage Segmentation Pipeline
          </h2>
          <p className="text-xs text-ink-secondary">
            Click any step to focus it in the viewer above · Executed in {result.metadata.inference_duration_ms.toFixed(1)} ms ({result.metadata.device.toUpperCase()}) · Categorical mask only (no probability maps)
          </p>
        </div>
        <StatusBadge tone={result.postprocessing_applied ? "accent" : "neutral"}>
          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
          <span>{result.postprocessing_applied ? "Morphology Applied" : "Raw = Final Prediction"}</span>
        </StatusBadge>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {stages.map((st, idx) => {
          const isSelected = idx === selectedStageIdx;
          return (
            <div key={st.id} className="flex items-stretch gap-2">
              <button
                type="button"
                onClick={() => {
                  setSelectedStageIdx(idx);
                  st.onOpen?.();
                }}
                aria-pressed={isSelected}
                className={`flex w-full flex-col justify-between rounded-2xl border p-3.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  isSelected
                    ? "border-accent bg-accent-subtle/35"
                    : "border-border-subtle/80 bg-surface-secondary/20 hover:border-accent/60"
                }`}
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-semibold text-accent">{st.step}</span>
                    <span className="font-mono text-ink-secondary">{st.dims}</span>
                  </div>
                  <StageCardThumbnail
                    title={st.name}
                    width={st.width}
                    height={st.height}
                    mriBase64={st.mriBase64}
                    maskBase64={st.maskBase64}
                    mode={st.mode}
                  />
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-ink">{st.name}</div>
                    <p className="text-xs leading-relaxed text-ink-secondary">{st.explanation}</p>
                  </div>
                </div>
                <div className="mt-3 border-t border-border-subtle/60 pt-2 text-[11px] font-medium text-ink-secondary">
                  {st.sourceBadge}
                </div>
              </button>
              {idx < stages.length - 1 && (
                <ArrowRight
                  className="hidden h-4 w-4 shrink-0 self-center text-ink-secondary/60 lg:block"
                  aria-hidden="true"
                />
              )}
            </div>
          );
        })}
      </div>

      <p className="border-t border-border-subtle/60 pt-3 text-xs text-ink-secondary">
        <span className="font-medium text-ink">{activeStage.step} ({activeStage.name}): </span>
        {activeStage.explanation} · Source: <span className="text-ink">{activeStage.sourceBadge}</span>
      </p>
    </section>
  );
}
