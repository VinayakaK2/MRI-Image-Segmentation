import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { StatusBadge } from "@/components/common/StatusBadge";
import { OverviewMriTile } from "@/components/dashboard/OverviewMriTile";
import { REPRESENTATIVE_SLICE, useRepresentativeMri } from "@/hooks/use-representative-mri";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import { formatScore } from "@/utils/formatters";

interface CardiacAnatomyShowcaseSectionProps {
  backendReady: boolean;
}

const ANATOMICAL_DESCRIPTIONS: Record<number, string> = {
  0: "Non-cardiac thoracic structures excluded from foreground overlap averages.",
  1: "Crescent-shaped right ventricular blood cavity adjacent to the septum.",
  2: "Muscular annular wall enclosing the left ventricle; most sensitive to spatial blur.",
  3: "Central left ventricular blood cavity with high contrast on clean cine MRI.",
};

/** Section 3: Actual ACDC cardiac MRI slice showing Original MRI, Reference Ground Truth, and Model Prediction. */
export function CardiacAnatomyShowcaseSection({
  backendReady,
}: CardiacAnatomyShowcaseSectionProps) {
  const cleanQuery = useRepresentativeMri({ type: "clean" }, backendReady);
  const res = cleanQuery.data;

  return (
    <section
      id="cardiac-segmentation-visual"
      aria-labelledby="anatomy-showcase-heading"
      className="scroll-mt-28 space-y-8 border-t border-border-subtle/80 pt-12 sm:pt-14"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-1.5">
          <h2 id="anatomy-showcase-heading" className="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
            Cardiac MRI &amp; Anatomical Segmentation
          </h2>
          <p className="max-w-2xl text-sm leading-relaxed text-ink-secondary">
            Single-slice illustrative example ({REPRESENTATIVE_SLICE.patientId} · Slice {REPRESENTATIVE_SLICE.sliceIndex}) from the canonical checkpoint — distinct from 15-patient and 131-slice cohort averages.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {res?.metrics && (
            <StatusBadge tone="accent">
              Single-slice FG Dice: {formatScore(res.metrics.mean_dice_foreground, 4)} ({REPRESENTATIVE_SLICE.patientId}, slice {REPRESENTATIVE_SLICE.sliceIndex})
            </StatusBadge>
          )}
          <Link
            to="/segmentation"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-accent transition-colors hover:text-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <span>Explore Interactive Slices</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>
      </div>

      {/* Prominent Open Visual Comparison Stage */}
      {!backendReady ? (
        <div className="rounded-2xl border border-border-subtle bg-surface p-6 text-sm text-ink-secondary">
          Real ACDC MRI visualization requires the local FastAPI backend and loaded model checkpoint. No placeholder or stock cardiac images are shown.
        </div>
      ) : cleanQuery.isLoading ? (
        <div
          aria-busy="true"
          aria-label="Loading representative ACDC MRI comparison"
          className="grid grid-cols-1 gap-6 md:grid-cols-3"
        >
          {Array.from({ length: 3 }).map((_, i) => (
            <div
              key={i}
              className="h-72 animate-pulse rounded-2xl border border-border-subtle bg-surface-secondary"
            />
          ))}
        </div>
      ) : cleanQuery.isError || !res ? (
        <div className="rounded-2xl border border-border-subtle bg-[var(--status-warning-bg)] p-6 text-sm text-status-warning">
          Representative ACDC slice preview could not be retrieved from <span className="font-mono">POST /api/v1/inference/segment</span>. Metrics below remain verified from canonical Phase 4/5 files.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-3 lg:gap-8">
          <OverviewMriTile
            title="Original Cardiac MRI"
            badgeText={`${res.input_preview_model_space.width}×${res.input_preview_model_space.height}`}
            mode="mri"
            size="lg"
            width={res.input_preview_model_space.width}
            height={res.input_preview_model_space.height}
            mriBase64={res.input_preview_model_space.png_base64}
            subtitle={`Standardized 2D short-axis ED frame (${res.metadata.pathology_group} group) fed into LightweightUNet2D.`}
          />
          {res.ground_truth_available && res.ground_truth_model_space_mask ? (
            <OverviewMriTile
              title="Reference Ground Truth"
              badgeText="Expert Contour"
              mode="overlay"
              size="lg"
              width={res.ground_truth_model_space_mask.width}
              height={res.ground_truth_model_space_mask.height}
              mriBase64={res.input_preview_model_space.png_base64}
              maskBase64={res.ground_truth_model_space_mask.data_base64}
              subtitle="ACDC clinical reference annotation marking RV, Myocardium, and LV boundaries."
            />
          ) : (
            <div className="flex items-center justify-center rounded-2xl border border-border-subtle bg-surface p-6 text-xs text-ink-secondary">
              Ground-truth mask unavailable for this slice.
            </div>
          )}
          <OverviewMriTile
            title="Model-Predicted Segmentation"
            badgeText={res.metrics ? `Dice ${formatScore(res.metrics.mean_dice_foreground, 4)}` : "Predicted"}
            mode="overlay"
            size="lg"
            width={res.model_space_mask.width}
            height={res.model_space_mask.height}
            mriBase64={res.input_preview_model_space.png_base64}
            maskBase64={res.model_space_mask.data_base64}
            subtitle={
              res.metrics
                ? `Single-slice Epoch 44 contour (not cohort metric): RV ${formatScore(
                    res.metrics.dice_per_class.rv,
                    3
                  )} · MYO ${formatScore(res.metrics.dice_per_class.myo, 3)} · LV ${formatScore(
                    res.metrics.dice_per_class.lv,
                    3
                  )}.`
                : "Canonical Epoch 44 predicted anatomical contours (single slice)."
            }
          />
        </div>
      )}

      {/* Calm Open Anatomical Class Legend (no redundant card borders) */}
      <div className="grid grid-cols-1 gap-x-8 gap-y-4 border-t border-border-subtle/70 pt-6 sm:grid-cols-2 lg:grid-cols-4">
        {ANATOMICAL_CLASS_SPEC.map((cls) => (
          <div key={cls.id} className="flex items-start gap-3 text-xs">
            <span
              className="mt-1 h-3 w-3 shrink-0 rounded-sm ring-1 ring-white/20"
              style={{ backgroundColor: cls.cssVar }}
              aria-hidden="true"
            />
            <div className="space-y-1">
              <div className="font-medium text-ink">
                {cls.id}: {cls.label}
              </div>
              <p className="text-xs leading-relaxed text-ink-secondary">
                {ANATOMICAL_DESCRIPTIONS[cls.id]}
              </p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
