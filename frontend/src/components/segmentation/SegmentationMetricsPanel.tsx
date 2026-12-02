import { StatusBadge } from "@/components/common/StatusBadge";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import type { SegmentResponse } from "@/types/api";
import { formatScore, formatSignedDelta } from "@/utils/formatters";

interface SegmentationMetricsPanelProps {
  result: SegmentResponse | null;
}

const CLASS_ORDER = [
  { key: "rv", specIndex: 1, label: "RV (Right Ventricle)" },
  { key: "myo", specIndex: 2, label: "MYO (Myocardium)" },
  { key: "lv", specIndex: 3, label: "LV (Left Ventricle)" },
  { key: "background", specIndex: 0, label: "Background" },
] as const;

/** Displays single-slice Dice and IoU strictly when matching ground truth is available. */
export function SegmentationMetricsPanel({ result }: SegmentationMetricsPanelProps) {
  if (!result) {
    return null;
  }

  if (!result.ground_truth_available || !result.metrics) {
    return (
      <section aria-labelledby="seg-metrics-heading" className="rounded-card border border-border-subtle bg-surface p-4">
        <h2 id="seg-metrics-heading" className="text-base font-semibold text-ink">
          Segmentation Quality Metrics
        </h2>
        <p className="mt-2 rounded-lg border border-border-subtle bg-surface-secondary/40 px-3 py-2.5 text-xs text-ink-secondary">
          Ground truth unavailable — segmentation quality metrics cannot be calculated.
        </p>
      </section>
    );
  }

  const { metrics, raw_metrics: rawMetrics, postprocessing_applied: morphApplied } = result;
  const diceDelta =
    morphApplied && rawMetrics
      ? metrics.mean_dice_foreground - rawMetrics.mean_dice_foreground
      : null;

  return (
    <section
      aria-labelledby="seg-metrics-heading"
      className="animate-workstation-enter rounded-card border border-border-subtle bg-surface p-4 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="seg-metrics-heading" className="text-base font-semibold text-ink">
            Single-Slice Evaluation Metrics
          </h2>
          <p className="mt-0.5 text-[11px] text-ink-secondary">
            Sample: {metrics.sample_description} · Aggregation: {metrics.aggregation_level} · Space: {metrics.evaluation_space} (not patient-level 3D pooled)
          </p>
        </div>
        <StatusBadge tone="success">GT Validated</StatusBadge>
      </div>

      {/* Overall Foreground Summary */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-3">
          <div className="text-[11px] text-ink-secondary">Mean Foreground Dice (RV, MYO, LV)</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono text-xl font-semibold text-ink">
            <span>{formatScore(metrics.mean_dice_foreground, 4)}</span>
            {diceDelta !== null && (
              <span className="text-xs font-medium text-accent">
                ({formatSignedDelta(diceDelta, 4)} vs raw)
              </span>
            )}
          </div>
          {morphApplied && rawMetrics && (
            <div className="mt-0.5 font-mono text-[10px] text-ink-secondary">
              Raw Stage 3: {formatScore(rawMetrics.mean_dice_foreground, 4)}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-3">
          <div className="text-[11px] text-ink-secondary">Mean Foreground IoU (Jaccard)</div>
          <div className="mt-1 font-mono text-xl font-semibold text-ink">
            {formatScore(metrics.mean_iou_foreground, 4)}
          </div>
          {morphApplied && rawMetrics && (
            <div className="mt-0.5 font-mono text-[10px] text-ink-secondary">
              Raw Stage 3: {formatScore(rawMetrics.mean_iou_foreground, 4)}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-3">
          <div className="text-[11px] text-ink-secondary">All-Class Mean Dice / IoU (0–3)</div>
          <div className="mt-1 font-mono text-base font-semibold text-ink">
            {formatScore(metrics.mean_dice_all, 4)} / {formatScore(metrics.mean_iou_all, 4)}
          </div>
          <div className="mt-0.5 text-[10px] text-ink-secondary">
            HD95 not computed (unsupported in src/evaluation/metrics.py)
          </div>
        </div>
      </div>

      {/* Per-Class Breakdown */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {CLASS_ORDER.map(({ key, specIndex, label }) => {
          const spec = ANATOMICAL_CLASS_SPEC[specIndex];
          const dice = metrics.dice_per_class[key];
          const iou = metrics.iou_per_class[key];
          const rawDice = rawMetrics?.dice_per_class[key];
          const predPx = result.model_space_mask.pixel_counts_per_class[String(spec.id)] ?? 0;
          const gtPx = result.ground_truth_model_space_mask?.pixel_counts_per_class[String(spec.id)] ?? null;

          return (
            <div
              key={key}
              className="rounded-xl border border-border-subtle bg-surface-secondary/30 p-3 text-xs"
            >
              <div className="flex items-center gap-1.5 font-semibold text-ink">
                <span
                  className="h-2.5 w-2.5 rounded-sm"
                  style={{ backgroundColor: spec.cssVar }}
                  aria-hidden="true"
                />
                <span>{label}</span>
              </div>
              <div className="mt-2 space-y-0.5 font-mono text-[11px]">
                <div className="flex justify-between">
                  <span className="text-ink-secondary">Dice:</span>
                  <span className="font-semibold text-ink">{formatScore(dice, 4)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-ink-secondary">IoU:</span>
                  <span className="text-ink">{formatScore(iou, 4)}</span>
                </div>
                {morphApplied && rawDice !== undefined && (
                  <div className="flex justify-between text-[10px] text-ink-secondary">
                    <span>Raw Δ:</span>
                    <span>{formatSignedDelta(dice - rawDice, 4)}</span>
                  </div>
                )}
                <div className="flex justify-between text-[10px] text-ink-secondary">
                  <span>Pixels (Pred/GT):</span>
                  <span>
                    {predPx} / {gtPx ?? "—"}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
