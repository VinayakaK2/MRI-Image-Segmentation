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
      <section aria-labelledby="seg-metrics-heading" className="rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7">
        <h2 id="seg-metrics-heading" className="text-lg font-semibold text-ink">
          Segmentation Performance (Single 2D Slice)
        </h2>
        <p className="mt-2 text-sm text-ink-secondary">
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
      className="animate-workstation-enter space-y-6 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="max-w-3xl space-y-1.5">
          <h2 id="seg-metrics-heading" className="text-lg font-semibold text-ink">
            Single-Slice Evaluation Metrics
          </h2>
          <p className="text-xs leading-relaxed text-ink-secondary">
            Evaluated strictly on this single 2D slice (<span className="font-mono text-ink">{metrics.sample_description}</span>, standardized 256×256 space — not patient-level or cohort performance).{" "}
            <span className="font-medium text-ink">Dice</span> measures overlap with the reference boundary, and{" "}
            <span className="font-medium text-ink">IoU</span> measures intersection over combined region area — neither represents clinical diagnostic accuracy.
          </p>
        </div>
        <StatusBadge tone="success">GT Validated</StatusBadge>
      </div>

      {/* Overall Foreground Summary (Calm 3-column divided strip, zero nested boxes) */}
      <div className="grid grid-cols-1 divide-y divide-border-subtle/70 border-y border-border-subtle/70 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
        <div className="space-y-1 py-4 sm:pr-6">
          <div className="text-xs text-ink-secondary">Mean Foreground Dice (RV, MYO, LV)</div>
          <div className="flex items-baseline gap-2.5 font-mono text-2xl font-semibold text-ink tabular-nums">
            <span>{formatScore(metrics.mean_dice_foreground, 4)}</span>
            {diceDelta !== null && (
              <span className="text-xs font-medium text-accent">
                ({formatSignedDelta(diceDelta, 4)} vs raw)
              </span>
            )}
          </div>
          {morphApplied && rawMetrics && (
            <div className="font-mono text-xs text-ink-secondary">
              Raw prediction: {formatScore(rawMetrics.mean_dice_foreground, 4)}
            </div>
          )}
        </div>

        <div className="space-y-1 py-4 sm:px-6">
          <div className="text-xs text-ink-secondary">Mean Foreground IoU (Jaccard)</div>
          <div className="font-mono text-2xl font-semibold text-ink tabular-nums">
            {formatScore(metrics.mean_iou_foreground, 4)}
          </div>
          {morphApplied && rawMetrics && (
            <div className="font-mono text-xs text-ink-secondary">
              Raw prediction: {formatScore(rawMetrics.mean_iou_foreground, 4)}
            </div>
          )}
        </div>

        <div className="space-y-1 py-4 sm:pl-6">
          <div className="text-xs text-ink-secondary">All-Class Mean Dice / IoU (0–3)</div>
          <div className="font-mono text-xl font-semibold text-ink tabular-nums">
            {formatScore(metrics.mean_dice_all, 4)} / {formatScore(metrics.mean_iou_all, 4)}
          </div>
          <div className="text-xs text-ink-secondary">
            HD95 boundary distance not computed in this pipeline
          </div>
        </div>
      </div>

      {/* Clean Per-Structure Breakdown */}
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
        {CLASS_ORDER.map(({ key, specIndex, label }) => {
          const spec = ANATOMICAL_CLASS_SPEC[specIndex];
          const dice = metrics.dice_per_class[key];
          const iou = metrics.iou_per_class[key];
          const rawDice = rawMetrics?.dice_per_class[key];
          const predPx = result.model_space_mask.pixel_counts_per_class[String(spec.id)] ?? 0;
          const gtPx = result.ground_truth_model_space_mask?.pixel_counts_per_class[String(spec.id)] ?? null;

          return (
            <div key={key} className="space-y-2.5 text-xs">
              <div className="flex items-center gap-2 font-semibold text-ink">
                <span
                  className="h-3 w-3 shrink-0 rounded-sm"
                  style={{ backgroundColor: spec.cssVar }}
                  aria-hidden="true"
                />
                <span>{label}</span>
              </div>
              <dl className="space-y-1 font-mono text-xs tabular-nums">
                <div className="flex items-baseline justify-between gap-2">
                  <dt className="text-ink-secondary">Dice</dt>
                  <dd className="font-semibold text-ink">{formatScore(dice, 4)}</dd>
                </div>
                <div className="flex items-baseline justify-between gap-2">
                  <dt className="text-ink-secondary">IoU</dt>
                  <dd className="text-ink">{formatScore(iou, 4)}</dd>
                </div>
                {morphApplied && rawDice !== undefined && (
                  <div className="flex items-baseline justify-between gap-2 text-[11px] text-ink-secondary">
                    <dt>Raw Δ</dt>
                    <dd>{formatSignedDelta(dice - rawDice, 4)}</dd>
                  </div>
                )}
                <div className="flex items-baseline justify-between gap-2 text-[11px] text-ink-secondary">
                  <dt className="whitespace-nowrap">Pixels (Pred / GT)</dt>
                  <dd className="whitespace-nowrap text-ink">
                    {predPx} / {gtPx ?? "—"}
                  </dd>
                </div>
              </dl>
            </div>
          );
        })}
      </div>
    </section>
  );
}
