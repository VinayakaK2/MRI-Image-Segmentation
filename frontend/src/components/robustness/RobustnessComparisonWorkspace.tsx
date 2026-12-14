import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { EmptyStatePanel, ErrorStatePanel } from "@/components/common/StateMessage";
import { StatusBadge } from "@/components/common/StatusBadge";
import type {
  RobustnessFamilyId,
  RobustnessSeverityId,
} from "@/hooks/use-robustness-comparison";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import type { SegmentResponse } from "@/types/api";
import { formatScore, formatSignedDelta } from "@/utils/formatters";
import {
  computeForegroundDiffCounts,
  DEFAULT_CLASS_VISIBILITY,
  extractMaskLabels,
  loadBase64Png,
  renderMedicalCanvas,
  type ClassVisibilityMap,
  type DecodedLabelMask,
  type DiffAgreementCounts,
} from "@/utils/mask-canvas";

export type RobustnessViewMode =
  | "input_mri"
  | "prediction_overlay"
  | "all_with_gt"
  | "difference_vs_gt";

interface ViewportTransform {
  zoom: number;
  panX: number;
  panY: number;
}

interface SynchronizedCanvasPaneProps {
  title: string;
  subtitle?: string;
  width: number;
  height: number;
  mriImg: HTMLImageElement | null;
  primaryMask: DecodedLabelMask | null;
  secondaryGtMask?: DecodedLabelMask | null;
  renderMode: "mri" | "overlay" | "difference";
  opacity: number;
  classVisibility: ClassVisibilityMap;
  transform: ViewportTransform;
  isDragging: boolean;
  onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => void;
  onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => void;
  onPointerUp: (e: React.PointerEvent<HTMLDivElement>) => void;
  onWheelZoom: (deltaY: number) => void;
  fallbackPngBase64: string | null;
  diffCounts?: DiffAgreementCounts | null;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 6.0;
const ZOOM_STEP = 0.25;

function SynchronizedCanvasPane({
  title,
  subtitle,
  width,
  height,
  mriImg,
  primaryMask,
  secondaryGtMask,
  renderMode,
  opacity,
  classVisibility,
  transform,
  isDragging,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onWheelZoom,
  fallbackPngBase64,
  diffCounts = null,
}: SynchronizedCanvasPaneProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    renderMedicalCanvas(canvas, {
      width,
      height,
      backgroundImage: mriImg,
      primaryMask,
      secondaryGtMask,
      mode: renderMode,
      opacity,
      visibility: classVisibility,
    });
  }, [width, height, mriImg, primaryMask, secondaryGtMask, renderMode, opacity, classVisibility]);

  return (
    <figure className="flex flex-col space-y-2.5">
      <div className="flex items-baseline justify-between gap-2 px-0.5">
        <span className="text-sm font-medium text-ink">{title}</span>
        <span className="font-mono text-[11px] text-ink-secondary">
          {width} × {height} px
        </span>
      </div>

      <div
        role="img"
        aria-label={`${title} (${width} × ${height})`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onWheel={(e) => {
          e.preventDefault();
          onWheelZoom(e.deltaY);
        }}
        className={`relative flex h-[300px] select-none items-center justify-center overflow-hidden rounded-2xl border border-border-subtle/80 bg-[var(--mri-canvas-bg)] p-3 sm:h-[360px] lg:h-[400px] ${
          isDragging ? "cursor-grabbing" : "cursor-grab"
        }`}
        style={{ touchAction: "none" }}
      >
        <div
          style={{
            transform: `translate3d(${transform.panX}px, ${transform.panY}px, 0) scale(${transform.zoom})`,
            transformOrigin: "center center",
            aspectRatio: `${width} / ${height}`,
          }}
          className={`relative h-full max-h-full max-w-full ${
            isDragging ? "" : "transition-transform duration-150 ease-out"
          }`}
        >
          <canvas
            ref={canvasRef}
            width={width}
            height={height}
            data-testid={`robustness-canvas-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
            className="block h-full w-full object-contain"
            style={{
              aspectRatio: `${width} / ${height}`,
              imageRendering: transform.zoom >= 1.5 ? "pixelated" : "auto",
            }}
          />
          {fallbackPngBase64 && (
            <img
              src={`data:image/png;base64,${fallbackPngBase64}`}
              alt={title}
              width={width}
              height={height}
              className="sr-only"
            />
          )}
        </div>
      </div>

      {subtitle && (
        <figcaption className="px-0.5 text-xs leading-relaxed text-ink-secondary">
          {subtitle}
        </figcaption>
      )}

      {diffCounts && (
        <div className="flex flex-wrap items-center gap-3 px-0.5 text-[11px] text-ink-secondary">
          <span>Match: {diffCounts.truePositivePixels} px</span>
          <span className="inline-flex items-center gap-1 text-ink">
            <span className="h-2 w-2 rounded-sm bg-[#f59e0b]" aria-hidden="true" />
            Extra ({diffCounts.falsePositivePixels} px)
          </span>
          <span className="inline-flex items-center gap-1 text-ink">
            <span className="h-2 w-2 rounded-sm bg-[#ec4899]" aria-hidden="true" />
            Missed ({diffCounts.falseNegativePixels} px)
          </span>
        </div>
      )}
    </figure>
  );
}

interface RobustnessComparisonWorkspaceProps {
  selectedFamily: RobustnessFamilyId;
  selectedSeverity: RobustnessSeverityId;
  cleanResult: SegmentResponse | null;
  corruptedResult: SegmentResponse | null;
  isLoading: boolean;
  error: Error | null;
  onRetry: () => void;
  hasSelection: boolean;
  backendReady: boolean;
  conditionAvailable: boolean;
}

const FAMILY_NAMES: Record<RobustnessFamilyId, string> = {
  gaussian_noise: "Gaussian Noise",
  gaussian_blur: "Gaussian Blur",
  contrast_reduction: "Contrast Reduction",
};

/** Sections E & F: Synchronized MRI & Segmentation comparison between Clean, Corrupted, and Ground Truth. */
export function RobustnessComparisonWorkspace({
  selectedFamily,
  selectedSeverity,
  cleanResult,
  corruptedResult,
  isLoading,
  error,
  onRetry,
  hasSelection,
  backendReady,
  conditionAvailable,
}: RobustnessComparisonWorkspaceProps) {
  const [viewMode, setViewMode] = useState<RobustnessViewMode>("prediction_overlay");
  const [opacity, setOpacity] = useState<number>(0.7);
  const [classVisibility, setClassVisibility] = useState<ClassVisibilityMap>(
    DEFAULT_CLASS_VISIBILITY
  );
  const [transform, setTransform] = useState<ViewportTransform>({ zoom: 1, panX: 0, panY: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragOriginRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  const [cleanMriImg, setCleanMriImg] = useState<HTMLImageElement | null>(null);
  const [corruptMriImg, setCorruptMriImg] = useState<HTMLImageElement | null>(null);
  const [cleanMask, setCleanMask] = useState<DecodedLabelMask | null>(null);
  const [corruptMask, setCorruptMask] = useState<DecodedLabelMask | null>(null);
  const [gtMask, setGtMask] = useState<DecodedLabelMask | null>(null);

  const gtAvailable = Boolean(
    cleanResult?.ground_truth_available &&
      corruptedResult?.ground_truth_available &&
      cleanResult.ground_truth_model_space_mask
  );

  // Fall back safely from GT-dependent modes if the selected slice has no Ground Truth
  useEffect(() => {
    if (!gtAvailable && (viewMode === "all_with_gt" || viewMode === "difference_vs_gt")) {
      setViewMode("prediction_overlay");
    }
  }, [gtAvailable, viewMode]);

  // Decode aligned 256x256 model-space MRI images and discrete categorical masks asynchronously
  useEffect(() => {
    if (!cleanResult || !corruptedResult) {
      setCleanMriImg(null);
      setCorruptMriImg(null);
      setCleanMask(null);
      setCorruptMask(null);
      setGtMask(null);
      return undefined;
    }

    const controller = new AbortController();
    let active = true;
    const width = cleanResult.input_preview_model_space.width;
    const height = cleanResult.input_preview_model_space.height;

    async function decodeAll() {
      if (!cleanResult || !corruptedResult) {
        return;
      }
      try {
        const [cImg, dImg, cMaskImg, dMaskImg, gMaskImg] = await Promise.all([
          loadBase64Png(cleanResult.input_preview_model_space.png_base64, controller.signal),
          loadBase64Png(corruptedResult.input_preview_model_space.png_base64, controller.signal),
          loadBase64Png(cleanResult.model_space_mask.data_base64, controller.signal),
          loadBase64Png(corruptedResult.model_space_mask.data_base64, controller.signal),
          cleanResult.ground_truth_model_space_mask
            ? loadBase64Png(cleanResult.ground_truth_model_space_mask.data_base64, controller.signal)
            : Promise.resolve(null),
        ]);

        if (!active) {
          return;
        }
        setCleanMriImg(cImg);
        setCorruptMriImg(dImg);
        setCleanMask(extractMaskLabels(cMaskImg, width, height));
        setCorruptMask(extractMaskLabels(dMaskImg, width, height));
        setGtMask(gMaskImg ? extractMaskLabels(gMaskImg, width, height) : null);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
      }
    }

    void decodeAll();
    return () => {
      active = false;
      controller.abort();
    };
  }, [cleanResult, corruptedResult]);

  const cleanDiffCounts = useMemo<DiffAgreementCounts | null>(() => {
    if (viewMode !== "difference_vs_gt" || !cleanMask || !gtMask) {
      return null;
    }
    try {
      return computeForegroundDiffCounts(cleanMask, gtMask, classVisibility);
    } catch {
      return null;
    }
  }, [viewMode, cleanMask, gtMask, classVisibility]);

  const corruptDiffCounts = useMemo<DiffAgreementCounts | null>(() => {
    if (viewMode !== "difference_vs_gt" || !corruptMask || !gtMask) {
      return null;
    }
    try {
      return computeForegroundDiffCounts(corruptMask, gtMask, classVisibility);
    } catch {
      return null;
    }
  }, [viewMode, corruptMask, gtMask, classVisibility]);

  const clampZoom = (next: number) =>
    Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(next.toFixed(2))));

  const handleZoomIn = () => setTransform((t) => ({ ...t, zoom: clampZoom(t.zoom + ZOOM_STEP) }));
  const handleZoomOut = () => setTransform((t) => ({ ...t, zoom: clampZoom(t.zoom - ZOOM_STEP) }));
  const handleReset = () => setTransform({ zoom: 1, panX: 0, panY: 0 });
  const handleWheelZoom = (deltaY: number) => {
    const step = deltaY < 0 ? 0.15 : -0.15;
    setTransform((t) => ({ ...t, zoom: clampZoom(t.zoom + step) }));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setIsDragging(true);
    dragOriginRef.current = {
      x: e.clientX,
      y: e.clientY,
      panX: transform.panX,
      panY: transform.panY,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !dragOriginRef.current) {
      return;
    }
    const dx = e.clientX - dragOriginRef.current.x;
    const dy = e.clientY - dragOriginRef.current.y;
    setTransform((t) => ({
      ...t,
      panX: dragOriginRef.current ? dragOriginRef.current.panX + dx : t.panX,
      panY: dragOriginRef.current ? dragOriginRef.current.panY + dy : t.panY,
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.releasePointerCapture?.(e.pointerId);
    setIsDragging(false);
    dragOriginRef.current = null;
  };

  const handleToggleClass = (classId: 0 | 1 | 2 | 3) => {
    setClassVisibility((prev) => ({
      ...prev,
      [classId]: !prev[classId],
    }));
  };

  if (!hasSelection) {
    return (
      <section aria-labelledby="robustness-workspace-heading">
        <EmptyStatePanel
          title="Select a patient and ED slice"
          message="Choose an ACDC held-out test patient and End-Diastole slice above to compare clean and degraded MRI segmentation."
        />
      </section>
    );
  }

  if (!conditionAvailable) {
    return (
      <section aria-labelledby="robustness-workspace-heading">
        <EmptyStatePanel
          title="Selected condition unavailable"
          message="This combination of corruption family and severity is not available in the canonical Phase 4 configuration."
        />
      </section>
    );
  }

  if (error) {
    return (
      <section aria-labelledby="robustness-workspace-heading">
        <ErrorStatePanel
          title="Unable to generate live clean vs. corrupted slice comparison"
          message={error.message}
          onRetry={onRetry}
        />
      </section>
    );
  }

  if (!backendReady && !cleanResult && !corruptedResult) {
    return (
      <section aria-labelledby="robustness-workspace-heading">
        <EmptyStatePanel
          title="Live MRI comparison waiting for backend inference engine"
          message="The FastAPI inference model must be initialized to generate live clean vs. corrupted slice comparisons. Canonical cohort results remain displayed below when available."
        />
      </section>
    );
  }

  if (isLoading || !cleanResult || !corruptedResult) {
    return (
      <section
        aria-labelledby="robustness-workspace-heading"
        aria-busy="true"
        className="space-y-4 rounded-2xl border border-border-subtle/85 bg-surface p-6 sm:p-8"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="space-y-1">
            <h2 id="robustness-workspace-heading" className="text-lg font-semibold text-ink">
              Clean vs. Corrupted MRI &amp; Segmentation Comparison
            </h2>
            <p className="text-xs text-ink-secondary">
              Running exploratory single-slice inference on the selected condition…
            </p>
          </div>
          <StatusBadge tone="neutral">Loading Pair</StatusBadge>
        </div>
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="h-[340px] animate-pulse rounded-2xl bg-surface-secondary" />
          <div className="h-[340px] animate-pulse rounded-2xl bg-surface-secondary" />
        </div>
      </section>
    );
  }

  const width = cleanResult.input_preview_model_space.width;
  const height = cleanResult.input_preview_model_space.height;
  const familyName = FAMILY_NAMES[selectedFamily];
  const severityTitle = `${selectedSeverity.charAt(0).toUpperCase() + selectedSeverity.slice(1)} ${familyName}`;

  const cleanMetrics = cleanResult.metrics;
  const corruptMetrics = corruptedResult.metrics;
  const sliceDiceDelta =
    cleanMetrics && corruptMetrics
      ? corruptMetrics.mean_dice_foreground - cleanMetrics.mean_dice_foreground
      : null;
  const sliceIouDelta =
    cleanMetrics && corruptMetrics
      ? corruptMetrics.mean_iou_foreground - cleanMetrics.mean_iou_foreground
      : null;

  return (
    <section
      aria-labelledby="robustness-workspace-heading"
      className="space-y-6 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      {/* Header & Single-Slice Exploratory Disclosure */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <h2 id="robustness-workspace-heading" className="text-lg font-semibold text-ink">
            Clean vs. Corrupted MRI &amp; Segmentation Comparison
          </h2>
          <p className="text-xs text-ink-secondary">
            Aligned 256×256 model-space comparison on{" "}
            <span className="font-medium text-ink">
              {cleanResult.metadata.patient_id} · Slice {cleanResult.metadata.slice_index}
            </span>{" "}
            ({cleanResult.metadata.pathology_group}) · Exploratory single-slice inspection (not cohort-level Phase 4 performance)
          </p>
        </div>

        <StatusBadge tone="warning">
          <span>Exploratory Single-Slice Inference</span>
        </StatusBadge>
      </div>

      {/* View Mode Tabs */}
      <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="Robustness comparison view modes">
        {(
          [
            { id: "prediction_overlay", label: "Clean vs. Corrupted Predictions" },
            { id: "input_mri", label: "Clean vs. Corrupted MRI Inputs" },
            { id: "all_with_gt", label: "Clean · Corrupted · Reference GT", requiresGt: true },
            { id: "difference_vs_gt", label: "Difference vs. Reference GT", requiresGt: true },
          ] as Array<{ id: RobustnessViewMode; label: string; requiresGt?: boolean }>
        ).map((tab) => {
          const disabled = Boolean(tab.requiresGt && !gtAvailable);
          const active = viewMode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              disabled={disabled}
              title={disabled ? "Ground truth unavailable for this slice" : tab.label}
              onClick={() => !disabled && setViewMode(tab.id)}
              className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                active
                  ? "border-accent bg-accent-subtle text-accent"
                  : "border-border-subtle bg-surface-secondary/35 text-ink hover:border-accent/60"
              } disabled:cursor-not-allowed disabled:opacity-50`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Synchronized Zoom/Pan/Reset & Overlay Opacity Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border-subtle/70 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleZoomOut}
            aria-label="Zoom out"
            title="Zoom out synchronized canvases"
            className="inline-flex h-8 items-center rounded-lg border border-border-subtle bg-surface px-2.5 text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <span className="min-w-[48px] text-center font-mono text-xs font-medium text-ink tabular-nums">
            {Math.round(transform.zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={handleZoomIn}
            aria-label="Zoom in"
            title="Zoom in synchronized canvases"
            className="inline-flex h-8 items-center rounded-lg border border-border-subtle bg-surface px-2.5 text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={handleReset}
            aria-label="Reset view"
            title="Reset zoom and pan"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 text-xs font-medium text-ink-secondary hover:border-accent hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {transform.zoom === 1 ? (
              <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          {viewMode !== "input_mri" && (
            <label className="flex items-center gap-2.5 text-xs text-ink-secondary">
              <span>Overlay Opacity</span>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={Math.round(opacity * 100)}
                onChange={(e) => setOpacity(Number(e.target.value) / 100)}
                aria-label="Overlay opacity"
                className="h-1.5 w-24 cursor-pointer accent-[var(--accent)]"
              />
              <span className="w-9 text-right font-mono text-ink tabular-nums">
                {Math.round(opacity * 100)}%
              </span>
            </label>
          )}
          <span className="font-mono text-[11px] text-ink-secondary">
            Aligned Model Space ({height}×{width})
          </span>
        </div>
      </div>

      {/* Geometry Cropping & Contrast Normalization Notes (Disclosed Honestly) */}
      {cleanResult.geometry.was_cropped && (
        <div className="flex items-start gap-2.5 rounded-xl border border-border-subtle bg-[var(--status-warning-bg)] px-4 py-2.5 text-xs text-status-warning">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            Original slice geometry ({cleanResult.geometry.original_height}×{cleanResult.geometry.original_width}) exceeded 256×256 and was center-cropped for model inference; peripheral cropped regions and NIfTI affine transforms are not preserved.
          </span>
        </div>
      )}

      {/* Synchronized Comparison Grid */}
      {viewMode === "input_mri" ? (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <SynchronizedCanvasPane
            title="Clean Original MRI (Model Space)"
            subtitle="Uncorrupted standardized 2D slice prior to synthetic degradation."
            width={width}
            height={height}
            mriImg={cleanMriImg}
            primaryMask={null}
            renderMode="mri"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={cleanResult.input_preview_model_space.png_base64}
          />
          <SynchronizedCanvasPane
            title={`Corrupted MRI — ${severityTitle}`}
            subtitle={
              selectedFamily === "contrast_reduction"
                ? "Note: display previews rescale intensities to [0, 255]; the normalized tensor fed to the model retained attenuated contrast."
                : `MRI input degraded with ${severityTitle.toLowerCase()}.`
            }
            width={width}
            height={height}
            mriImg={corruptMriImg}
            primaryMask={null}
            renderMode="mri"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={corruptedResult.input_preview_model_space.png_base64}
          />
        </div>
      ) : viewMode === "all_with_gt" ? (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <SynchronizedCanvasPane
            title="Clean Model Prediction"
            subtitle={
              cleanMetrics
                ? `Single-slice Dice: ${formatScore(cleanMetrics.mean_dice_foreground, 4)}`
                : undefined
            }
            width={width}
            height={height}
            mriImg={cleanMriImg}
            primaryMask={cleanMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={cleanResult.input_preview_model_space.png_base64}
          />
          <SynchronizedCanvasPane
            title={`${severityTitle} Prediction`}
            subtitle={
              corruptMetrics
                ? `Single-slice Dice: ${formatScore(corruptMetrics.mean_dice_foreground, 4)}`
                : undefined
            }
            width={width}
            height={height}
            mriImg={corruptMriImg}
            primaryMask={corruptMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={corruptedResult.input_preview_model_space.png_base64}
          />
          <SynchronizedCanvasPane
            title="Reference Ground Truth"
            subtitle="ACDC clinical expert annotation (RV, MYO, LV)."
            width={width}
            height={height}
            mriImg={cleanMriImg}
            primaryMask={gtMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={cleanResult.input_preview_model_space.png_base64}
          />
        </div>
      ) : viewMode === "difference_vs_gt" ? (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <SynchronizedCanvasPane
            title="Clean Prediction vs. Reference GT"
            subtitle="Class colors indicate exact pixel agreement; amber/magenta indicate mismatch."
            width={width}
            height={height}
            mriImg={cleanMriImg}
            primaryMask={cleanMask}
            secondaryGtMask={gtMask}
            renderMode="difference"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={cleanResult.input_preview_model_space.png_base64}
            diffCounts={cleanDiffCounts}
          />
          <SynchronizedCanvasPane
            title={`${severityTitle} vs. Reference GT`}
            subtitle="Shifts highlight where image degradation altered predicted cardiac contours."
            width={width}
            height={height}
            mriImg={corruptMriImg}
            primaryMask={corruptMask}
            secondaryGtMask={gtMask}
            renderMode="difference"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={corruptedResult.input_preview_model_space.png_base64}
            diffCounts={corruptDiffCounts}
          />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <SynchronizedCanvasPane
            title="Clean Model Prediction"
            subtitle={
              cleanMetrics
                ? `Clean single-slice Dice: ${formatScore(cleanMetrics.mean_dice_foreground, 4)} (RV ${formatScore(
                    cleanMetrics.dice_per_class.rv,
                    3
                  )} · MYO ${formatScore(cleanMetrics.dice_per_class.myo, 3)} · LV ${formatScore(
                    cleanMetrics.dice_per_class.lv,
                    3
                  )})`
                : "Clean categorical prediction overlay."
            }
            width={width}
            height={height}
            mriImg={cleanMriImg}
            primaryMask={cleanMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={cleanResult.input_preview_model_space.png_base64}
          />
          <SynchronizedCanvasPane
            title={`Corrupted Model Prediction (${severityTitle})`}
            subtitle={
              corruptMetrics
                ? `Corrupted single-slice Dice: ${formatScore(
                    corruptMetrics.mean_dice_foreground,
                    4
                  )} (RV ${formatScore(corruptMetrics.dice_per_class.rv, 3)} · MYO ${formatScore(
                    corruptMetrics.dice_per_class.myo,
                    3
                  )} · LV ${formatScore(corruptMetrics.dice_per_class.lv, 3)})`
                : "Corrupted categorical prediction overlay."
            }
            width={width}
            height={height}
            mriImg={corruptMriImg}
            primaryMask={corruptMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={corruptedResult.input_preview_model_space.png_base64}
          />
        </div>
      )}

      {/* Anatomical Legend & Class Visibility Controls */}
      <div className="flex flex-col gap-3 border-t border-border-subtle/70 pt-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="mr-1 font-medium text-ink-secondary">
            {viewMode !== "input_mri" ? "Show / Hide Anatomy:" : "Anatomical Classes:"}
          </span>
          {ANATOMICAL_CLASS_SPEC.map((cls) => {
            const clsId = cls.id as 0 | 1 | 2 | 3;
            const visible = classVisibility[clsId];
            if (viewMode === "input_mri") {
              return (
                <span key={cls.id} className="inline-flex items-center gap-1.5 px-2 py-1 text-xs text-ink-secondary">
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-sm border border-white/25"
                    style={{ backgroundColor: cls.cssVar }}
                    aria-hidden="true"
                  />
                  <span>
                    {cls.id}: {cls.label}
                  </span>
                </span>
              );
            }
            return (
              <button
                key={cls.id}
                type="button"
                aria-pressed={visible}
                onClick={() => handleToggleClass(clsId)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  visible
                    ? "border-border-subtle bg-surface text-ink shadow-sm"
                    : "border-border-subtle/50 bg-surface-secondary/30 text-ink-secondary opacity-55"
                }`}
              >
                <span
                  className="inline-block h-2.5 w-2.5 rounded-sm border border-white/25"
                  style={{ backgroundColor: cls.cssVar }}
                  aria-hidden="true"
                />
                <span>
                  {cls.id}: {cls.code}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Exploratory Single-Slice Quantitative Summary (strictly gated by matching GT) */}
      <div className="border-t border-border-subtle/70 pt-4">
        {cleanMetrics && corruptMetrics ? (
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="space-y-0.5 text-xs text-ink-secondary">
              <div className="font-medium text-ink">
                Selected-Slice Exploratory Metrics ({cleanResult.metadata.patient_id} · Slice{" "}
                {cleanResult.metadata.slice_index})
              </div>
              <div>
                Single 2D slice overlap vs. reference annotation (not cohort-level Phase 4 performance).
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-6 font-mono text-xs tabular-nums">
              <div>
                <div className="text-[11px] font-sans text-ink-secondary">Slice FG Dice</div>
                <div className="font-semibold text-ink">
                  {formatScore(cleanMetrics.mean_dice_foreground, 4)} →{" "}
                  {formatScore(corruptMetrics.mean_dice_foreground, 4)}{" "}
                  <span className="text-ink-secondary">
                    ({formatSignedDelta(sliceDiceDelta, 4)})
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[11px] font-sans text-ink-secondary">Slice FG IoU</div>
                <div className="font-semibold text-ink">
                  {formatScore(cleanMetrics.mean_iou_foreground, 4)} →{" "}
                  {formatScore(corruptMetrics.mean_iou_foreground, 4)}{" "}
                  <span className="text-ink-secondary">
                    ({formatSignedDelta(sliceIouDelta, 4)})
                  </span>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-ink-secondary">
            Ground truth unavailable for this slice — single-slice Dice, IoU, and reference comparison cannot be calculated.
          </p>
        )}
      </div>
    </section>
  );
}
