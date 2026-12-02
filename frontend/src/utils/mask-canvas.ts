/** Theme-invariant canvas rendering utilities for lossless ACDC {0,1,2,3} masks and overlays. */

export type ClassVisibilityMap = Record<0 | 1 | 2 | 3, boolean>;

export const DEFAULT_CLASS_VISIBILITY: ClassVisibilityMap = {
  0: false,
  1: true,
  2: true,
  3: true,
};

/** RGB palette synchronized with ANATOMICAL_CLASS_SPEC CSS tokens (--class-*-color). */
export const CLASS_RGB_PALETTE: Record<0 | 1 | 2 | 3, readonly [number, number, number]> = {
  0: [17, 24, 39],   // Background (#111827) in standalone categorical mask view
  1: [239, 68, 68],  // RV (#ef4444)
  2: [34, 197, 94],  // MYO (#22c55e)
  3: [59, 130, 246], // LV (#3b82f6)
};

/** Palette used strictly for GT-vs-Prediction discrepancy visualization (256x256 model space). */
export const DIFF_PALETTE = {
  falsePositive: [245, 158, 11] as const, // Amber (#f59e0b): predicted foreground not in GT
  falseNegative: [236, 72, 153] as const, // Magenta (#ec4899): missed GT foreground
};

export interface DecodedLabelMask {
  width: number;
  height: number;
  labels: Uint8Array;
}

export interface DiffAgreementCounts {
  truePositivePixels: number;
  falsePositivePixels: number;
  falseNegativePixels: number;
}

/** Loads a base64 PNG data URL into an HTMLImageElement cleanly. */
export function loadBase64Png(base64Data: string, signal?: AbortSignal): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const img = new Image();
    const cleanup = () => {
      img.onload = null;
      img.onerror = null;
      signal?.removeEventListener("abort", onAbort);
    };
    const onAbort = () => {
      cleanup();
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    img.onload = () => {
      cleanup();
      resolve(img);
    };
    img.onerror = () => {
      cleanup();
      reject(new Error("Failed to decode base64 PNG image."));
    };
    img.src = `data:image/png;base64,${base64Data}`;
  });
}

/** Extracts discrete integer labels {0, 1, 2, 3} from a loaded lossless mode='L' mask PNG. */
export function extractMaskLabels(
  maskImage: HTMLImageElement,
  expectedWidth: number,
  expectedHeight: number
): DecodedLabelMask | null {
  const canvas = document.createElement("canvas");
  canvas.width = expectedWidth;
  canvas.height = expectedHeight;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    return null;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, expectedWidth, expectedHeight);
  ctx.drawImage(maskImage, 0, 0, expectedWidth, expectedHeight);
  const imgData = ctx.getImageData(0, 0, expectedWidth, expectedHeight);
  const rgba = imgData.data;
  const totalPixels = expectedWidth * expectedHeight;
  const labels = new Uint8Array(totalPixels);
  for (let i = 0; i < totalPixels; i += 1) {
    const val = rgba[i * 4];
    labels[i] = val <= 3 ? val : 0;
  }
  return { width: expectedWidth, height: expectedHeight, labels };
}

/** Counts pixel agreement/disagreement on spatially aligned prediction and ground-truth masks. */
export function computeForegroundDiffCounts(
  predMask: DecodedLabelMask,
  gtMask: DecodedLabelMask,
  visibility: ClassVisibilityMap
): DiffAgreementCounts {
  if (
    predMask.width !== gtMask.width ||
    predMask.height !== gtMask.height ||
    predMask.labels.length !== gtMask.labels.length
  ) {
    throw new Error("Prediction and ground-truth masks must share identical spatial dimensions.");
  }

  let tp = 0;
  let fp = 0;
  let fn = 0;
  const len = predMask.labels.length;

  for (let i = 0; i < len; i += 1) {
    const p = predMask.labels[i] as 0 | 1 | 2 | 3;
    const g = gtMask.labels[i] as 0 | 1 | 2 | 3;
    const pActive = p !== 0 && visibility[p];
    const gActive = g !== 0 && visibility[g];

    if (pActive && gActive && p === g) {
      tp += 1;
    } else {
      if (pActive && p !== g) {
        fp += 1;
      }
      if (gActive && p !== g) {
        fn += 1;
      }
    }
  }

  return { truePositivePixels: tp, falsePositivePixels: fp, falseNegativePixels: fn };
}

export interface CanvasRenderOptions {
  width: number;
  height: number;
  backgroundImage: HTMLImageElement | null;
  primaryMask: DecodedLabelMask | null;
  secondaryGtMask?: DecodedLabelMask | null;
  mode: "mri" | "mask" | "overlay" | "difference";
  opacity: number;
  visibility: ClassVisibilityMap;
}

/** Draws the requested MRI, categorical mask, transparent overlay, or GT diff frame onto a canvas. */
export function renderMedicalCanvas(
  canvas: HTMLCanvasElement,
  options: CanvasRenderOptions
): void {
  const { width, height, backgroundImage, primaryMask, secondaryGtMask, mode, opacity, visibility } = options;
  if (canvas.width !== width) {
    canvas.width = width;
  }
  if (canvas.height !== height) {
    canvas.height = height;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return;
  }

  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, width, height);

  if (mode !== "mask" && backgroundImage) {
    ctx.drawImage(backgroundImage, 0, 0, width, height);
  }

  if (mode === "mri" || !primaryMask) {
    return;
  }

  if (primaryMask.width !== width || primaryMask.height !== height) {
    return;
  }

  const offscreen = document.createElement("canvas");
  offscreen.width = width;
  offscreen.height = height;
  const offCtx = offscreen.getContext("2d");
  if (!offCtx) {
    return;
  }

  const outData = offCtx.createImageData(width, height);
  const pixels = outData.data;
  const alphaByte =
    mode === "mask"
      ? 255
      : Math.max(0, Math.min(255, Math.round(opacity * 255)));
  const total = width * height;

  if (mode === "difference" && secondaryGtMask) {
    if (secondaryGtMask.width !== width || secondaryGtMask.height !== height) {
      return;
    }
    for (let i = 0; i < total; i += 1) {
      const p = primaryMask.labels[i] as 0 | 1 | 2 | 3;
      const g = secondaryGtMask.labels[i] as 0 | 1 | 2 | 3;
      const pVis = p !== 0 && visibility[p];
      const gVis = g !== 0 && visibility[g];
      if (!pVis && !gVis) {
        continue;
      }
      const offset = i * 4;
      if (pVis && gVis && p === g) {
        const [r, gr, b] = CLASS_RGB_PALETTE[p];
        pixels[offset] = r;
        pixels[offset + 1] = gr;
        pixels[offset + 2] = b;
        pixels[offset + 3] = alphaByte;
      } else if (gVis && p !== g) {
        // False Negative (missed GT pixel) takes priority if prediction differed or omitted
        const [r, gr, b] = DIFF_PALETTE.falseNegative;
        pixels[offset] = r;
        pixels[offset + 1] = gr;
        pixels[offset + 2] = b;
        pixels[offset + 3] = Math.max(alphaByte, 180);
      } else if (pVis && p !== g) {
        const [r, gr, b] = DIFF_PALETTE.falsePositive;
        pixels[offset] = r;
        pixels[offset + 1] = gr;
        pixels[offset + 2] = b;
        pixels[offset + 3] = Math.max(alphaByte, 180);
      }
    }
  } else {
    for (let i = 0; i < total; i += 1) {
      const label = primaryMask.labels[i] as 0 | 1 | 2 | 3;
      const isVisible = visibility[label];
      if (!isVisible) {
        continue;
      }
      if (mode === "overlay" && label === 0) {
        continue;
      }
      const [r, g, b] = CLASS_RGB_PALETTE[label];
      const offset = i * 4;
      pixels[offset] = r;
      pixels[offset + 1] = g;
      pixels[offset + 2] = b;
      pixels[offset + 3] = mode === "mask" && label === 0 ? 255 : alphaByte;
    }
  }

  offCtx.putImageData(outData, 0, 0);
  ctx.drawImage(offscreen, 0, 0, width, height);
}
