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
    <div className="flex h-28 items-center justify-center overflow-hidden rounded-lg bg-[var(--mri-canvas-bg)] p-1.5">
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        aria-label={title}
        className="max-h-full max-w-full object-contain"
        style={{ aspectRatio: `${width} / ${height}` }}
      />
    </div>
  );
}

/** 5-stage visual pipeline timeline separating original MRI, model tensor, raw argmax, morphology, and overlay. */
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
      explanation: `Raw ACDC frame${result.metadata.ed_frame} short-axis slice (${result.geometry.original_height}×${result.geometry.original_width})`,
      dims: `${result.geometry.original_width} × ${result.geometry.original_height}`,
      sourceBadge: "Backend Display-Space",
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
      name: "Preprocessed MRI",
      explanation: `Final float32 tensor (${result.geometry.model_width}×${result.geometry.model_height}) fed to U-Net (${result.metadata.registered_experiment_arm})`,
      dims: `${result.input_preview_model_space.width} × ${result.input_preview_model_space.height}`,
      sourceBadge: "Backend Model Input",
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
      explanation: "Discrete categorical mask from argmax(logits) BEFORE morphology (raw probabilities not returned)",
      dims: `${result.raw_model_space_mask.width} × ${result.raw_model_space_mask.height}`,
      sourceBadge: "Backend Argmax Mask",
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
        ? "After LCC + small component pruning & MYO hole fill (≤16 px)"
        : "No post-processing enabled — identical to Stage 3 raw prediction",
      dims: `${result.model_space_mask.width} × ${result.model_space_mask.height}`,
      sourceBadge: result.postprocessing_applied ? "Backend Morphology" : "Unmodified (Raw)",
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
      explanation: "Final categorical mask composited transparently atop Original MRI for visual review",
      dims: `${result.geometry.original_width} × ${result.geometry.original_height}`,
      sourceBadge: "Visualization Composite",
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
      className="animate-workstation-enter rounded-card border border-border-subtle bg-surface p-4 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="pipeline-timeline-heading" className="text-base font-semibold text-ink">
            5-Stage Segmentation Pipeline
          </h2>
          <p className="mt-0.5 text-[11px] text-ink-secondary">
            Execution telemetry: {result.metadata.inference_duration_ms.toFixed(1)} ms on {result.metadata.device.toUpperCase()} · Logits/probabilities not returned (categorical argmax only)
          </p>
        </div>
        <StatusBadge tone={result.postprocessing_applied ? "accent" : "neutral"}>
          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
          <span>{result.postprocessing_applied ? "Morphology Applied" : "Raw = Final Prediction"}</span>
        </StatusBadge>
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
        {stages.map((st, idx) => {
          const isSelected = idx === selectedStageIdx;
          return (
            <div key={st.id} className="relative flex items-stretch">
              <button
                type="button"
                onClick={() => {
                  setSelectedStageIdx(idx);
                  st.onOpen?.();
                }}
                aria-pressed={isSelected}
                className={`flex w-full flex-col justify-between rounded-xl border p-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  isSelected
                    ? "border-accent bg-accent-subtle/40"
                    : "border-border-subtle bg-surface-secondary/30 hover:border-accent/60"
                }`}
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-1 text-[10px]">
                    <span className="font-semibold uppercase tracking-wide text-accent">{st.step}</span>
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
                  <div>
                    <div className="text-xs font-semibold text-ink">{st.name}</div>
                    <p className="mt-0.5 text-[11px] leading-snug text-ink-secondary">{st.explanation}</p>
                  </div>
                </div>
                <div className="mt-2 border-t border-border-subtle pt-1.5 text-[10px] font-medium text-ink-secondary">
                  {st.sourceBadge}
                </div>
              </button>
              {idx < stages.length - 1 && (
                <ArrowRight
                  className="mx-0.5 hidden h-3.5 w-3.5 shrink-0 self-center text-ink-secondary lg:block"
                  aria-hidden="true"
                />
              )}
            </div>
          );
        })}
      </div>

      <div className="rounded-lg border border-border-subtle bg-surface-secondary/40 px-3 py-2 text-[11px] text-ink-secondary">
        <span className="font-semibold text-ink">{activeStage.step} ({activeStage.name}): </span>
        {activeStage.explanation} · Origin: <span className="font-medium text-ink">{activeStage.sourceBadge}</span>
      </div>
    </section>
  );
}
