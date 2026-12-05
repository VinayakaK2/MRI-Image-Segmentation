import { useEffect, useRef } from "react";
import {
  DEFAULT_CLASS_VISIBILITY,
  extractMaskLabels,
  loadBase64Png,
  renderMedicalCanvas,
} from "@/utils/mask-canvas";

interface OverviewMriTileProps {
  title: string;
  subtitle: string;
  width: number;
  height: number;
  mriBase64?: string | null;
  maskBase64?: string | null;
  mode: "mri" | "mask" | "overlay";
  badgeText?: string;
  size?: "md" | "lg";
}

/** Spacious, aspect-ratio-preserving medical canvas panel using theme-invariant ACDC anatomical colors. */
export function OverviewMriTile({
  title,
  subtitle,
  width,
  height,
  mriBase64 = null,
  maskBase64 = null,
  mode,
  badgeText,
  size = "md",
}: OverviewMriTileProps) {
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
        // Ignore aborted async image decodes on unmount or condition switch
      }
    }

    void paint();
    return () => {
      active = false;
      controller.abort();
    };
  }, [width, height, mriBase64, maskBase64, mode]);

  const stageHeight =
    size === "lg" ? "h-64 sm:h-72 lg:h-80" : "h-56 sm:h-64 lg:h-72";

  return (
    <figure className="flex flex-col space-y-3">
      <div className="flex items-baseline justify-between gap-3 px-0.5">
        <span className="text-sm font-medium text-ink">{title}</span>
        {badgeText && (
          <span className="font-mono text-xs text-ink-secondary">{badgeText}</span>
        )}
      </div>

      <div
        className={`flex ${stageHeight} items-center justify-center overflow-hidden rounded-2xl border border-border-subtle/70 bg-[var(--mri-canvas-bg)] p-3`}
      >
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          aria-label={`${title} (${width} by ${height})`}
          className="max-h-full max-w-full object-contain"
          style={{ aspectRatio: `${width} / ${height}` }}
        />
        {mriBase64 && (
          <img
            src={`data:image/png;base64,${mriBase64}`}
            alt={title}
            width={width}
            height={height}
            className="sr-only"
          />
        )}
      </div>

      <figcaption className="px-0.5 text-xs leading-relaxed text-ink-secondary">
        {subtitle}
      </figcaption>
    </figure>
  );
}
