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
}

/** Aspect-ratio-preserving medical canvas tile using theme-invariant ACDC anatomical colors. */
export function OverviewMriTile({
  title,
  subtitle,
  width,
  height,
  mriBase64 = null,
  maskBase64 = null,
  mode,
  badgeText,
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

  return (
    <figure className="flex flex-col overflow-hidden rounded-xl border border-border-subtle bg-surface">
      <div className="flex items-center justify-between gap-2 border-b border-border-subtle bg-surface-secondary/50 px-3 py-2 text-xs">
        <span className="font-semibold text-ink">{title}</span>
        {badgeText && (
          <span className="font-mono text-[11px] text-ink-secondary">{badgeText}</span>
        )}
      </div>

      <div className="flex h-52 items-center justify-center bg-[var(--mri-canvas-bg)] p-2">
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

      <figcaption className="px-3 py-2 text-[11px] leading-snug text-ink-secondary">
        {subtitle}
      </figcaption>
    </figure>
  );
}
