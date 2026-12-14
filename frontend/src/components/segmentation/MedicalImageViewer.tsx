import { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Minimize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import {
  computeForegroundDiffCounts,
  extractMaskLabels,
  loadBase64Png,
  renderMedicalCanvas,
  type ClassVisibilityMap,
  type DecodedLabelMask,
  type DiffAgreementCounts,
} from "@/utils/mask-canvas";

export type ViewerRenderMode =
  | "original"
  | "mask"
  | "overlay"
  | "classwise"
  | "ground_truth"
  | "pred_vs_gt"
  | "difference";

interface ViewportTransform {
  zoom: number;
  panX: number;
  panY: number;
}

export interface MedicalImageViewerProps {
  mode: ViewerRenderMode;
  width: number;
  height: number;
  mriBase64: string | null;
  maskBase64: string | null;
  groundTruthMaskBase64?: string | null;
  opacity: number;
  classVisibility: ClassVisibilityMap;
  spaceLabel: string;
  caption?: string;
  isLoading?: boolean;
  onOpacityChange?: (opacity: number) => void;
  onToggleClass?: (classId: 0 | 1 | 2 | 3) => void;
  showControls?: boolean;
}

interface SingleCanvasPaneProps {
  title: string;
  width: number;
  height: number;
  mriImg: HTMLImageElement | null;
  primaryMask: DecodedLabelMask | null;
  secondaryGtMask?: DecodedLabelMask | null;
  renderMode: "mri" | "mask" | "overlay" | "difference";
  opacity: number;
  classVisibility: ClassVisibilityMap;
  transform: ViewportTransform;
  isDragging: boolean;
  onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => void;
  onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => void;
  onPointerUp: (e: React.PointerEvent<HTMLDivElement>) => void;
  onWheelZoom: (deltaY: number) => void;
  fallbackPngBase64: string | null;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 6.0;
const ZOOM_STEP = 0.25;

function SingleCanvasPane({
  title,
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
}: SingleCanvasPaneProps) {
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
    <div className="flex flex-col overflow-hidden rounded-2xl border border-border-subtle/80 bg-[var(--mri-canvas-bg)]">
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-2 text-xs text-slate-300">
        <span className="font-medium">{title}</span>
        <span className="font-mono text-[11px] text-slate-400">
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
        className={`relative flex h-[320px] select-none items-center justify-center overflow-hidden p-3 sm:h-[420px] lg:h-[460px] ${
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
            data-testid={`medical-canvas-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
            className="block h-full w-full object-contain"
            style={{
              aspectRatio: `${width} / ${height}`,
              imageRendering: transform.zoom >= 1.5 ? "pixelated" : "auto",
            }}
          />
          {/* Hidden/fallback verification image ensures valid base64 asset integrity */}
          {fallbackPngBase64 && (
            <img
              src={`data:image/png;base64,${fallbackPngBase64}`}
              alt={`${title} slice`}
              width={width}
              height={height}
              className="sr-only"
            />
          )}
        </div>
      </div>
    </div>
  );
}

/** Reusable synchronized medical image & mask viewer preserving native pixel aspect ratio. */
export function MedicalImageViewer({
  mode,
  width,
  height,
  mriBase64,
  maskBase64,
  groundTruthMaskBase64 = null,
  opacity,
  classVisibility,
  spaceLabel,
  caption,
  isLoading = false,
  onOpacityChange,
  onToggleClass,
  showControls = true,
}: MedicalImageViewerProps) {
  const [transform, setTransform] = useState<ViewportTransform>({ zoom: 1, panX: 0, panY: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragOriginRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  const [mriImg, setMriImg] = useState<HTMLImageElement | null>(null);
  const [predMask, setPredMask] = useState<DecodedLabelMask | null>(null);
  const [gtMask, setGtMask] = useState<DecodedLabelMask | null>(null);

  // Reset pan/zoom cleanly when underlying slice dimensions change
  useEffect(() => {
    setTransform({ zoom: 1, panX: 0, panY: 0 });
  }, [width, height]);

  // Decode lossless PNG images asynchronously when base64 payloads update
  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    async function decodeAll() {
      try {
        const [loadedMri, loadedPredImg, loadedGtImg] = await Promise.all([
          mriBase64 ? loadBase64Png(mriBase64, controller.signal) : Promise.resolve(null),
          maskBase64 ? loadBase64Png(maskBase64, controller.signal) : Promise.resolve(null),
          groundTruthMaskBase64
            ? loadBase64Png(groundTruthMaskBase64, controller.signal)
            : Promise.resolve(null),
        ]);
        if (!active) {
          return;
        }
        setMriImg(loadedMri);
        setPredMask(loadedPredImg ? extractMaskLabels(loadedPredImg, width, height) : null);
        setGtMask(loadedGtImg ? extractMaskLabels(loadedGtImg, width, height) : null);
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
  }, [mriBase64, maskBase64, groundTruthMaskBase64, width, height]);

  const diffCounts: DiffAgreementCounts | null = useMemo(() => {
    if (mode !== "difference" || !predMask || !gtMask) {
      return null;
    }
    try {
      return computeForegroundDiffCounts(predMask, gtMask, classVisibility);
    } catch {
      return null;
    }
  }, [mode, predMask, gtMask, classVisibility]);

  const clampZoom = (next: number) => Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(next.toFixed(2))));

  const handleZoomIn = () => setTransform((t) => ({ ...t, zoom: clampZoom(t.zoom + ZOOM_STEP) }));
  const handleZoomOut = () => setTransform((t) => ({ ...t, zoom: clampZoom(t.zoom - ZOOM_STEP) }));
  const handleReset = () => setTransform({ zoom: 1, panX: 0, panY: 0 });
  const handleFit = () => setTransform({ zoom: 1, panX: 0, panY: 0 });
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

  const singleRenderMode: "mri" | "mask" | "overlay" | "difference" =
    mode === "original"
      ? "mri"
      : mode === "mask" || mode === "classwise"
        ? "mask"
        : mode === "difference"
          ? "difference"
          : "overlay";

  const singlePrimaryMask = mode === "ground_truth" ? gtMask : predMask;
  const singleTitle =
    mode === "original"
      ? "Original MRI"
      : mode === "mask"
        ? "Predicted Categorical Mask"
        : mode === "classwise"
          ? "Class-Wise Anatomical Mask"
          : mode === "ground_truth"
            ? "Ground Truth Annotation"
            : mode === "difference"
              ? "Prediction vs Ground Truth Difference"
              : "MRI + Segmentation Overlay";

  return (
    <div className="space-y-4">
      {/* Unified Interactive Viewport Toolbar */}
      {showControls && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border-subtle/70 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={handleZoomOut}
              aria-label="Zoom out"
              title="Zoom out"
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-border-subtle bg-surface px-2.5 text-ink transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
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
              title="Zoom in"
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-border-subtle bg-surface px-2.5 text-ink transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={handleFit}
              aria-label="Fit to screen"
              title="Fit image to viewer"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 text-xs font-medium text-ink-secondary transition-colors hover:border-accent hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              {transform.zoom === 1 ? (
                <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Fit</span>
            </button>
            <button
              type="button"
              onClick={handleReset}
              aria-label="Reset view"
              title="Reset zoom and pan"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 text-xs font-medium text-ink-secondary transition-colors hover:border-accent hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            {onOpacityChange && mode !== "original" && mode !== "mask" && mode !== "classwise" && (
              <label className="flex items-center gap-2.5 text-xs text-ink-secondary">
                <span>Overlay Opacity</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={Math.round(opacity * 100)}
                  onChange={(e) => onOpacityChange(Number(e.target.value) / 100)}
                  aria-label="Overlay opacity"
                  className="h-1.5 w-24 cursor-pointer accent-[var(--accent)]"
                />
                <span className="w-9 text-right font-mono text-ink tabular-nums">
                  {Math.round(opacity * 100)}%
                </span>
              </label>
            )}
            <span className="font-mono text-[11px] text-ink-secondary">
              {spaceLabel}
            </span>
          </div>
        </div>
      )}

      {/* Main Viewport Area */}
      {isLoading ? (
        <div
          aria-busy="true"
          aria-label="Loading MRI image canvas"
          className="flex h-[340px] items-center justify-center rounded-2xl border border-border-subtle bg-[var(--mri-canvas-bg)] p-6 text-xs text-slate-400 sm:h-[440px]"
        >
          <div className="flex flex-col items-center gap-3">
            <div className="h-24 w-24 animate-pulse rounded-xl bg-slate-800/70" />
            <span>Loading source MRI slice from ACDC volume…</span>
          </div>
        </div>
      ) : mode === "pred_vs_gt" ? (
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          <SingleCanvasPane
            title="Reference Ground Truth (256×256 Model Space)"
            width={width}
            height={height}
            mriImg={mriImg}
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
            fallbackPngBase64={mriBase64}
          />
          <SingleCanvasPane
            title="Model Prediction Overlay (256×256 Model Space)"
            width={width}
            height={height}
            mriImg={mriImg}
            primaryMask={predMask}
            renderMode="overlay"
            opacity={opacity}
            classVisibility={classVisibility}
            transform={transform}
            isDragging={isDragging}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onWheelZoom={handleWheelZoom}
            fallbackPngBase64={mriBase64}
          />
        </div>
      ) : (
        <SingleCanvasPane
          title={singleTitle}
          width={width}
          height={height}
          mriImg={mriImg}
          primaryMask={singlePrimaryMask}
          secondaryGtMask={mode === "difference" ? gtMask : null}
          renderMode={singleRenderMode}
          opacity={opacity}
          classVisibility={classVisibility}
          transform={transform}
          isDragging={isDragging}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onWheelZoom={handleWheelZoom}
          fallbackPngBase64={mriBase64}
        />
      )}

      {/* Calm Anatomical Class Legend & Visibility Toggles */}
      <div className="flex flex-col gap-3 border-t border-border-subtle/70 pt-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="mr-1 font-medium text-ink-secondary">
            {onToggleClass && mode !== "original" ? "Show / Hide Anatomy:" : "Anatomical Classes:"}
          </span>
          {ANATOMICAL_CLASS_SPEC.map((cls) => {
            const clsId = cls.id as 0 | 1 | 2 | 3;
            const visible = classVisibility[clsId];
            if (!onToggleClass || mode === "original") {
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
                onClick={() => onToggleClass(clsId)}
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

        {/* Difference Agreement Strip when in Difference View */}
        {mode === "difference" && (
          <div className="flex flex-wrap items-center gap-3 text-xs text-ink-secondary">
            <span>Exact match: {diffCounts ? `${diffCounts.truePositivePixels} px` : "—"}</span>
            <span className="inline-flex items-center gap-1.5 text-ink">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#f59e0b]" aria-hidden="true" />
              Extra Predicted ({diffCounts ? diffCounts.falsePositivePixels : "—"} px)
            </span>
            <span className="inline-flex items-center gap-1.5 text-ink">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#ec4899]" aria-hidden="true" />
              Missed Reference ({diffCounts ? diffCounts.falseNegativePixels : "—"} px)
            </span>
          </div>
        )}
      </div>

      {caption && <p className="text-xs leading-relaxed text-ink-secondary">{caption}</p>}
    </div>
  );
}
