import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Info, Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { EmptyStatePanel, ErrorStatePanel } from "@/components/common/StateMessage";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  formatConditionDisplayName,
  MITIGATION_FAMILY_META,
} from "@/components/mitigation/mitigation-metadata";
import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import type { PreprocessingStageArtifact, SegmentResponse } from "@/types/api";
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

export type MitigationWorkspaceMode = "pipeline_sequence" | "difference_vs_gt";

interface ViewportTransform {
  zoom: number;
  panX: number;
  panY: number;
}

interface SequenceCanvasCardProps {
  stepNumber: number;
  title: string;
  subtitle?: string;
  badgeText?: string;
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

/** Renders one aligned 256×256 canvas stage inside the synchronized Mitigation sequence viewer. */
function SequenceCanvasCard({
  stepNumber,
  title,
  subtitle,
  badgeText,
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
}: SequenceCanvasCardProps) {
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
    <figure className="flex flex-col space-y-2">
      <div className="flex items-start justify-between gap-2 px-0.5">
        <div className="min-w-0">
          <div className="text-[11px] font-medium text-ink-secondary">Stage {stepNumber}</div>
          <div className="text-sm font-medium leading-snug text-ink" title={title}>
            {title}
          </div>
        </div>
        <span className="shrink-0 font-mono text-[11px] text-ink-secondary">
          {badgeText ?? `${width} × ${height}`}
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
        className={`relative flex h-[270px] select-none items-center justify-center overflow-hidden rounded-2xl border border-border-subtle/80 bg-[var(--mri-canvas-bg)] p-2.5 sm:h-[320px] ${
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
            data-testid={`mitigation-canvas-stage-${stepNumber}`}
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

interface MitigationComparisonWorkspaceProps {
  selectedFamilyId: MitigationFamilyId;
  selectedConditionId: string;
  baselineResult: SegmentResponse | null;
  mitigatedResult: SegmentResponse | null;
  isLoading: boolean;
  error: Error | null;
  onRetry: () => void;
  hasSelection: boolean;
  backendReady: boolean;
}

/** Finds a named preprocessing stage from SegmentResponse without fabricating intermediates. */
function findStage(
  stages: PreprocessingStageArtifact[] | undefined,
  stageId: string
): PreprocessingStageArtifact | null {
  return stages?.find((s) => s.stage_id === stageId) ?? null;
}

/** Section C Workspace: Family-specific interactive MRI, preprocessing, refinement & GT inspection. */
export function MitigationComparisonWorkspace({
  selectedFamilyId,
  selectedConditionId,
  baselineResult,
  mitigatedResult,
  isLoading,
  error,
  onRetry,
  hasSelection,
  backendReady,
}: MitigationComparisonWorkspaceProps) {
  const [viewMode, setViewMode] = useState<MitigationWorkspaceMode>("pipeline_sequence");
  const [opacity, setOpacity] = useState<number>(0.7);
  const [classVisibility, setClassVisibility] = useState<ClassVisibilityMap>(
    DEFAULT_CLASS_VISIBILITY
  );
  const [transform, setTransform] = useState<ViewportTransform>({ zoom: 1, panX: 0, panY: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragOriginRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  const [degradedMriImg, setDegradedMriImg] = useState<HTMLImageElement | null>(null);
  const [restoredMriImg, setRestoredMriImg] = useState<HTMLImageElement | null>(null);
  const [rawMask, setRawMask] = useState<DecodedLabelMask | null>(null);
  const [mitigatedMask, setMitigatedMask] = useState<DecodedLabelMask | null>(null);
  const [baselineMask, setBaselineMask] = useState<DecodedLabelMask | null>(null);
  const [gtMask, setGtMask] = useState<DecodedLabelMask | null>(null);

  const gtAvailable = Boolean(
    baselineResult?.ground_truth_available &&
      mitigatedResult?.ground_truth_available &&
      baselineResult.ground_truth_model_space_mask
  );

  // Fall back safely when selected slice lacks ground truth
  useEffect(() => {
    if (!gtAvailable && viewMode === "difference_vs_gt") {
      setViewMode("pipeline_sequence");
    }
  }, [gtAvailable, viewMode]);

  const degradedStage = useMemo(() => {
    if (!baselineResult) {
      return null;
    }
    return (
      findStage(baselineResult.preprocessing_stages, "corrupted_input") ??
      findStage(baselineResult.preprocessing_stages, "zscore_normalized")
    );
  }, [baselineResult]);

  const restoredStage = useMemo(() => {
    if (!mitigatedResult) {
      return null;
    }
    return findStage(mitigatedResult.preprocessing_stages, "restored_model_input");
  }, [mitigatedResult]);

  // Decode aligned 256x256 backend PNGs and integer label masks asynchronously
  useEffect(() => {
    if (!baselineResult || !mitigatedResult) {
      setDegradedMriImg(null);
      setRestoredMriImg(null);
      setRawMask(null);
      setMitigatedMask(null);
      setBaselineMask(null);
      setGtMask(null);
      return undefined;
    }

    const controller = new AbortController();
    let active = true;
    const width = mitigatedResult.input_preview_model_space.width;
    const height = mitigatedResult.input_preview_model_space.height;

    const degradedB64 =
      degradedStage?.preview_png_base64 ?? baselineResult.input_preview_model_space.png_base64;
    const restoredB64 = restoredStage?.preview_png_base64 ?? null;

    async function decodeAll() {
      if (!baselineResult || !mitigatedResult) {
        return;
      }
      try {
        const [dImg, rImg, baseMaskImg, rawMaskImg, mitMaskImg, gtMaskImg] = await Promise.all([
          loadBase64Png(degradedB64, controller.signal),
          restoredB64 ? loadBase64Png(restoredB64, controller.signal) : Promise.resolve(null),
          loadBase64Png(baselineResult.model_space_mask.data_base64, controller.signal),
          loadBase64Png(mitigatedResult.raw_model_space_mask.data_base64, controller.signal),
          loadBase64Png(mitigatedResult.model_space_mask.data_base64, controller.signal),
          baselineResult.ground_truth_model_space_mask
            ? loadBase64Png(baselineResult.ground_truth_model_space_mask.data_base64, controller.signal)
            : Promise.resolve(null),
        ]);

        if (!active) {
          return;
        }
        setDegradedMriImg(dImg);
        setRestoredMriImg(rImg);
        setBaselineMask(extractMaskLabels(baseMaskImg, width, height));
        setRawMask(extractMaskLabels(rawMaskImg, width, height));
        setMitigatedMask(extractMaskLabels(mitMaskImg, width, height));
        setGtMask(gtMaskImg ? extractMaskLabels(gtMaskImg, width, height) : null);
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
  }, [baselineResult, mitigatedResult, degradedStage, restoredStage]);

  const baselineDiffCounts = useMemo<DiffAgreementCounts | null>(() => {
    if (viewMode !== "difference_vs_gt" || !baselineMask || !gtMask) {
      return null;
    }
    try {
      return computeForegroundDiffCounts(baselineMask, gtMask, classVisibility);
    } catch {
      return null;
    }
  }, [viewMode, baselineMask, gtMask, classVisibility]);

  const mitigatedDiffCounts = useMemo<DiffAgreementCounts | null>(() => {
    if (viewMode !== "difference_vs_gt" || !mitigatedMask || !gtMask) {
      return null;
    }
    try {
      return computeForegroundDiffCounts(mitigatedMask, gtMask, classVisibility);
    } catch {
      return null;
    }
  }, [viewMode, mitigatedMask, gtMask, classVisibility]);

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
      <section aria-labelledby="mitigation-workspace-heading">
        <EmptyStatePanel
          title="Select a patient and ED slice"
          message="Choose an ACDC held-out test patient and End-Diastole slice above to inspect live mitigation stages."
        />
      </section>
    );
  }

  if (error) {
    return (
      <section aria-labelledby="mitigation-workspace-heading">
        <ErrorStatePanel
          title="Unable to execute mitigation sequence comparison"
          message={error.message}
          onRetry={onRetry}
        />
      </section>
    );
  }

  if (!backendReady && !baselineResult && !mitigatedResult) {
    return (
      <section aria-labelledby="mitigation-workspace-heading">
        <EmptyStatePanel
          title="Live sequence inspection waiting for backend inference engine"
          message="The FastAPI inference engine must be initialized to preview single-slice mitigation stages. Canonical Phase 5 cohort results remain displayed below."
        />
      </section>
    );
  }

  if (isLoading || !baselineResult || !mitigatedResult) {
    return (
      <section
        aria-labelledby="mitigation-workspace-heading"
        aria-busy="true"
        className="space-y-4 rounded-2xl border border-border-subtle/85 bg-surface p-6 sm:p-8"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="space-y-1">
            <h2 id="mitigation-workspace-heading" className="text-lg font-semibold text-ink">
              Mitigation Processing Sequence Inspection
            </h2>
            <p className="text-xs text-ink-secondary">
              Executing paired unmitigated baseline and Phase 5 mitigation pipeline…
            </p>
          </div>
          <StatusBadge tone="neutral">Loading Pipeline</StatusBadge>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="h-[280px] animate-pulse rounded-2xl bg-surface-secondary" />
          <div className="h-[280px] animate-pulse rounded-2xl bg-surface-secondary" />
          <div className="h-[280px] animate-pulse rounded-2xl bg-surface-secondary" />
          <div className="h-[280px] animate-pulse rounded-2xl bg-surface-secondary" />
        </div>
      </section>
    );
  }

  const familyMeta = MITIGATION_FAMILY_META[selectedFamilyId];
  const width = mitigatedResult.input_preview_model_space.width;
  const height = mitigatedResult.input_preview_model_space.height;
  const degradedB64 =
    degradedStage?.preview_png_base64 ?? baselineResult.input_preview_model_space.png_base64;
  const restoredB64 = restoredStage?.preview_png_base64 ?? null;

  const baseMetrics = baselineResult.metrics;
  const mitMetrics = mitigatedResult.metrics;
  const sliceDiceDelta =
    baseMetrics && mitMetrics
      ? mitMetrics.mean_dice_foreground - baseMetrics.mean_dice_foreground
      : null;
  const sliceIouDelta =
    baseMetrics && mitMetrics
      ? mitMetrics.mean_iou_foreground - baseMetrics.mean_iou_foreground
      : null;

  const usesPreprocessingFilter =
    selectedFamilyId === "family_2_clahe_alone" ||
    selectedFamilyId === "family_3_clahe_plus_postproc" ||
    selectedFamilyId === "family_4_median_plus_postproc";
  const preprocessingFilterUnavailable = usesPreprocessingFilter && !restoredStage;

  // Build family-specific stage cards rather than forcing a single generic layout
  const renderSequenceCards = () => {
    const commonProps = {
      width,
      height,
      opacity,
      classVisibility,
      transform,
      isDragging,
      onPointerDown: handlePointerDown,
      onPointerMove: handlePointerMove,
      onPointerUp: handlePointerUp,
      onWheelZoom: handleWheelZoom,
    };

    if (selectedFamilyId === "family_1_postproc_alone") {
      return (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-3">
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={1}
            title="Original Raw Model Prediction"
            subtitle={`Unrefined argmax contours directly from LightweightUNet2D under ${formatConditionDisplayName(
              selectedConditionId
            ).toLowerCase()}.`}
            mriImg={degradedMriImg}
            primaryMask={rawMask}
            renderMode="overlay"
            fallbackPngBase64={degradedB64}
          />
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={2}
            title="Refined Mask (LCC + Hole Fill)"
            subtitle="After class-specific smallest-component pruning (RV≥30, MYO≥50, LV≥30 px) and MYO hole filling (≤16 px)."
            mriImg={degradedMriImg}
            primaryMask={mitigatedMask}
            renderMode="overlay"
            fallbackPngBase64={degradedB64}
          />
          {gtAvailable && (
            <SequenceCanvasCard
              {...commonProps}
              stepNumber={3}
              title="Reference Ground Truth"
              subtitle="ACDC expert reference contours aligned to 256×256 model space."
              mriImg={degradedMriImg}
              primaryMask={gtMask}
              renderMode="overlay"
              fallbackPngBase64={degradedB64}
            />
          )}
        </div>
      );
    }

    if (selectedFamilyId === "family_2_clahe_alone") {
      return (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={1}
            title="Degraded MRI Input"
            subtitle={
              selectedConditionId.includes("contrast")
                ? "Attenuated contrast in model space (PNG display rescales min–max for visibility)."
                : "Normalized input slice prior to enhancement."
            }
            mriImg={degradedMriImg}
            primaryMask={null}
            renderMode="mri"
            fallbackPngBase64={degradedB64}
          />
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={2}
            title="CLAHE-Processed MRI"
            subtitle="Local contrast histogram equalization (clip=0.01, 16×16) followed by re-Z-score normalization."
            mriImg={restoredMriImg}
            primaryMask={null}
            renderMode="mri"
            fallbackPngBase64={restoredB64}
          />
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={3}
            title="Model Prediction (After CLAHE)"
            subtitle="Segmented cardiac structures predicted on the CLAHE + re-normalized tensor."
            mriImg={restoredMriImg ?? degradedMriImg}
            primaryMask={mitigatedMask}
            renderMode="overlay"
            fallbackPngBase64={restoredB64 ?? degradedB64}
          />
          {gtAvailable && (
            <SequenceCanvasCard
              {...commonProps}
              stepNumber={4}
              title="Reference Ground Truth"
              subtitle="ACDC clinical expert contours."
              mriImg={degradedMriImg}
              primaryMask={gtMask}
              renderMode="overlay"
              fallbackPngBase64={degradedB64}
            />
          )}
        </div>
      );
    }

    const filterTitle =
      selectedFamilyId === "family_3_clahe_plus_postproc"
        ? "CLAHE-Processed MRI"
        : "Median-Filtered MRI (3×3)";
    const filterSubtitle =
      selectedFamilyId === "family_3_clahe_plus_postproc"
        ? "CLAHE (clip=0.01, 16×16) + re-Z-score before forward pass."
        : "3×3 median smoothing applied in normalized tensor space.";

    return (
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        <SequenceCanvasCard
          {...commonProps}
          stepNumber={1}
          title="Degraded MRI Input"
          subtitle="Controlled synthetic input condition before mitigation."
          mriImg={degradedMriImg}
          primaryMask={null}
          renderMode="mri"
          fallbackPngBase64={degradedB64}
        />
        <SequenceCanvasCard
          {...commonProps}
          stepNumber={2}
          title={filterTitle}
          subtitle={filterSubtitle}
          mriImg={restoredMriImg}
          primaryMask={null}
          renderMode="mri"
          fallbackPngBase64={restoredB64}
        />
        <SequenceCanvasCard
          {...commonProps}
          stepNumber={3}
          title="Raw Model Prediction"
          subtitle="U-Net argmax mask prior to morphological refinement."
          mriImg={restoredMriImg ?? degradedMriImg}
          primaryMask={rawMask}
          renderMode="overlay"
          fallbackPngBase64={restoredB64 ?? degradedB64}
        />
        <SequenceCanvasCard
          {...commonProps}
          stepNumber={4}
          title="Refined Prediction"
          subtitle="Final contours after connected-component pruning and hole filling."
          mriImg={restoredMriImg ?? degradedMriImg}
          primaryMask={mitigatedMask}
          renderMode="overlay"
          fallbackPngBase64={restoredB64 ?? degradedB64}
        />
        {gtAvailable && (
          <SequenceCanvasCard
            {...commonProps}
            stepNumber={5}
            title="Reference Ground Truth"
            subtitle="ACDC clinical expert annotation."
            mriImg={degradedMriImg}
            primaryMask={gtMask}
            renderMode="overlay"
            fallbackPngBase64={degradedB64}
          />
        )}
      </div>
    );
  };

  return (
    <section
      aria-labelledby="mitigation-workspace-heading"
      className="space-y-6 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      {/* Workspace Header & Single-Slice Exploratory Disclosure */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <h2 id="mitigation-workspace-heading" className="text-lg font-semibold text-ink">
            {familyMeta.shortTitle} — Live Sequence Comparison
          </h2>
          <p className="text-xs text-ink-secondary">
            {mitigatedResult.metadata.patient_id} · Slice {mitigatedResult.metadata.slice_index} (
            {mitigatedResult.metadata.pathology_group}) · Condition:{" "}
            <span className="font-medium text-ink">
              {formatConditionDisplayName(selectedConditionId)}
            </span>{" "}
            · Exploratory single-slice inspection
          </p>
        </div>

        <StatusBadge tone="warning">
          <span>Exploratory Single-Slice Inference</span>
        </StatusBadge>
      </div>

      {/* Mode Switch Tabs */}
      <div
        className="flex flex-wrap items-center gap-2"
        role="tablist"
        aria-label="Mitigation workspace view modes"
      >
        <button
          type="button"
          role="tab"
          aria-selected={viewMode === "pipeline_sequence"}
          onClick={() => setViewMode("pipeline_sequence")}
          className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
            viewMode === "pipeline_sequence"
              ? "border-accent bg-accent-subtle text-accent"
              : "border-border-subtle bg-surface-secondary/35 text-ink hover:border-accent/60"
          }`}
        >
          Pipeline Sequence ({familyMeta.shortTitle})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={viewMode === "difference_vs_gt"}
          disabled={!gtAvailable}
          title={
            !gtAvailable
              ? "Ground truth unavailable for this slice"
              : "Compare baseline vs. mitigated errors against Reference GT"
          }
          onClick={() => gtAvailable && setViewMode("difference_vs_gt")}
          className={`rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
            viewMode === "difference_vs_gt"
              ? "border-accent bg-accent-subtle text-accent"
              : "border-border-subtle bg-surface-secondary/35 text-ink hover:border-accent/60"
          } disabled:cursor-not-allowed disabled:opacity-50`}
        >
          Difference vs. Reference GT
        </button>
      </div>

      {/* Synchronized Zoom/Pan/Reset & Overlay Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border-subtle/70 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleZoomOut}
            aria-label="Zoom out"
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
            className="inline-flex h-8 items-center rounded-lg border border-border-subtle bg-surface px-2.5 text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex h-8 items-center gap-1 rounded-lg border border-border-subtle bg-surface px-2.5 text-xs font-medium text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {transform.zoom !== 1 ? (
              <Minimize2 className="h-3 w-3" aria-hidden="true" />
            ) : (
              <Maximize2 className="h-3 w-3" aria-hidden="true" />
            )}
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2.5 text-xs text-ink-secondary">
            <span>Overlay Opacity</span>
            <input
              type="range"
              aria-label="Overlay opacity"
              min={15}
              max={100}
              step={5}
              value={Math.round(opacity * 100)}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
              className="h-1.5 w-24 cursor-pointer accent-[var(--accent)]"
            />
            <span className="w-8 text-right font-mono text-ink tabular-nums">
              {Math.round(opacity * 100)}%
            </span>
          </label>
          <span className="text-[11px] text-ink-secondary">
            Model Space ({width}×{height})
          </span>
        </div>
      </div>

      {/* Notices: Missing Backend Artifact / Contrast Display Rescaling / Geometry Crop */}
      {preprocessingFilterUnavailable && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-ink">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" aria-hidden="true" />
          <span>
            Intermediate filter artifact (<code className="font-mono">restored_model_input</code>) was
            not exposed in the backend response for this request; unavailable stage previews are not
            fabricated on the client.
          </span>
        </div>
      )}

      {mitigatedResult.geometry.cropped_regions_unrecoverable && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-ink">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" aria-hidden="true" />
          <span>
            Original slice ({mitigatedResult.geometry.original_height}×
            {mitigatedResult.geometry.original_width}) exceeded 256×256 and was center-cropped for
            model inference; cropped peripheral pixels remain Background (0).
          </span>
        </div>
      )}

      {/* Main Sequence or Difference Canvases */}
      {viewMode === "difference_vs_gt" && gtAvailable ? (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <SequenceCanvasCard
            width={width}
            height={height}
            stepNumber={1}
            title="Unmitigated Baseline vs. Reference GT"
            subtitle="Class colors show exact foreground agreement; amber/magenta mark mismatch before mitigation."
            mriImg={degradedMriImg}
            primaryMask={baselineMask}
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
            fallbackPngBase64={degradedB64}
            diffCounts={baselineDiffCounts}
          />
          <SequenceCanvasCard
            width={width}
            height={height}
            stepNumber={2}
            title={`${familyMeta.shortTitle} vs. Reference GT`}
            subtitle="Shows anatomical contour differences remaining after the selected mitigation pipeline."
            mriImg={restoredMriImg ?? degradedMriImg}
            primaryMask={mitigatedMask}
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
            fallbackPngBase64={restoredB64 ?? degradedB64}
            diffCounts={mitigatedDiffCounts}
          />
        </div>
      ) : (
        renderSequenceCards()
      )}

      {/* Anatomical Legend & Class Visibility Controls */}
      <div className="flex flex-wrap items-center gap-2 border-t border-border-subtle/70 pt-3 text-xs">
        <span className="mr-1 font-medium text-ink-secondary">Show / Hide Anatomy:</span>
        {ANATOMICAL_CLASS_SPEC.map((cls) => {
          const clsId = cls.id as 0 | 1 | 2 | 3;
          const visible = classVisibility[clsId];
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

      {/* Exploratory Single-Slice Quantitative Summary (strictly gated on GT) */}
      <div className="border-t border-border-subtle/70 pt-4">
        {baseMetrics && mitMetrics ? (
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="space-y-0.5 text-xs text-ink-secondary">
              <div className="font-medium text-ink">
                Selected-Slice Exploratory Overlap ({mitigatedResult.metadata.patient_id} · Slice{" "}
                {mitigatedResult.metadata.slice_index})
              </div>
              <div>
                Single 2D slice overlap vs. reference annotation (exploratory only — not cohort-level
                Phase 5 evidence).
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-6 font-mono text-xs tabular-nums">
              <div>
                <div className="text-[11px] font-sans text-ink-secondary">
                  Slice FG Dice (Unmitigated → Mitigated)
                </div>
                <div className="font-semibold text-ink">
                  {formatScore(baseMetrics.mean_dice_foreground, 4)} →{" "}
                  {formatScore(mitMetrics.mean_dice_foreground, 4)}{" "}
                  <span className="text-ink-secondary">
                    ({formatSignedDelta(sliceDiceDelta, 4)})
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[11px] font-sans text-ink-secondary">
                  Slice FG IoU (Unmitigated → Mitigated)
                </div>
                <div className="font-semibold text-ink">
                  {formatScore(baseMetrics.mean_iou_foreground, 4)} →{" "}
                  {formatScore(mitMetrics.mean_iou_foreground, 4)}{" "}
                  <span className="text-ink-secondary">
                    ({formatSignedDelta(sliceIouDelta, 4)})
                  </span>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-ink-secondary">
            Ground truth unavailable for this slice — single-slice Dice, IoU, and reference contour
            comparison cannot be calculated.
          </p>
        )}
      </div>
    </section>
  );
}
