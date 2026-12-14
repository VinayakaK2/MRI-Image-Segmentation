import { useState } from "react";
import { ChevronDown, ChevronRight, Layers } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { GeometryMetadata, PreprocessingStageArtifact } from "@/types/api";

interface PreprocessingInspectionPanelProps {
  stages: PreprocessingStageArtifact[] | undefined;
  geometry: GeometryMetadata | undefined;
}

/** Image preparation walkthrough with progressive disclosure of raw float32 tensor and geometry telemetry. */
export function PreprocessingInspectionPanel({
  stages,
  geometry,
}: PreprocessingInspectionPanelProps) {
  const [showTelemetry, setShowTelemetry] = useState(false);

  if (!stages || stages.length === 0) {
    return null;
  }

  return (
    <section
      aria-labelledby="preproc-inspection-heading"
      className="animate-workstation-enter space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-7"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h2 id="preproc-inspection-heading" className="text-lg font-semibold text-ink">
            Image Preparation &amp; Technical Transparency
          </h2>
          <p className="text-xs leading-relaxed text-ink-secondary">
            Step-by-step preparation applied to the MRI slice prior to segmentation (dimension standardization → intensity normalization → optional variation/restoration).
          </p>
        </div>
        <StatusBadge tone="accent">
          <Layers className="h-3 w-3" aria-hidden="true" />
          <span>{stages.length} Backend Stages</span>
        </StatusBadge>
      </div>

      {/* Calm Stage Preview Grid */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
        {stages.map((stage) => (
          <article
            key={stage.stage_id}
            className="flex gap-3.5 border-t border-border-subtle/70 pt-4"
          >
            <div className="flex h-24 w-24 shrink-0 items-center justify-center overflow-hidden rounded-xl border border-border-subtle/60 bg-[var(--mri-canvas-bg)] p-1.5">
              <img
                src={`data:image/png;base64,${stage.preview_png_base64}`}
                alt={stage.title}
                width={stage.width}
                height={stage.height}
                className="max-h-full max-w-full object-contain"
                style={{ aspectRatio: `${stage.width} / ${stage.height}` }}
              />
            </div>

            <div className="min-w-0 flex-1 space-y-1.5 text-xs">
              <h3 className="font-semibold text-ink">{stage.title}</h3>
              <p className="text-xs leading-relaxed text-ink-secondary">{stage.description}</p>
              {showTelemetry && (
                <div className="space-y-1 pt-1 font-mono text-[11px] text-ink">
                  <div className="text-ink-secondary">
                    {stage.dtype} [{stage.tensor_shape.join("×")}]
                  </div>
                  <div className="grid grid-cols-2 gap-x-2 gap-y-0.5">
                    <span>min: {stage.stats.min.toFixed(3)}</span>
                    <span>max: {stage.stats.max.toFixed(3)}</span>
                    <span>mean: {stage.stats.mean.toFixed(3)}</span>
                    <span>std: {stage.stats.std.toFixed(3)}</span>
                  </div>
                  {stage.stats.p0_5 !== null && stage.stats.p99_5 !== null && (
                    <div className="text-ink-secondary">
                      p0.5–p99.5: [{stage.stats.p0_5.toFixed(2)}, {stage.stats.p99_5.toFixed(2)}] · NaN/Inf: {stage.stats.non_finite_count}
                    </div>
                  )}
                  <p className="font-sans text-[10px] leading-snug text-ink-secondary">
                    {stage.display_mapping_note}
                  </p>
                </div>
              )}
            </div>
          </article>
        ))}
      </div>

      {/* Collapsible Low-Level Telemetry & Geometry Disclosure */}
      <div className="border-t border-border-subtle/70 pt-3.5 space-y-3">
        <button
          type="button"
          onClick={() => setShowTelemetry((prev) => !prev)}
          aria-expanded={showTelemetry}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-accent transition-colors hover:text-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showTelemetry ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>Technical Telemetry (Float32 Tensor Stats, Geometry Bounds &amp; Display Mapping)</span>
        </button>

        {showTelemetry && geometry && (
          <div className="space-y-1.5 rounded-xl bg-surface-secondary/35 p-4 text-xs leading-relaxed text-ink-secondary">
            <div>
              <span className="font-medium text-ink">Geometry Record: </span>
              Original {geometry.original_height}×{geometry.original_width} → Model {geometry.model_height}×{geometry.model_width}
              {geometry.was_padded && (
                <span>
                  {" "}
                  · Pad (T:{geometry.pad_widths.top}, B:{geometry.pad_widths.bottom}, L:{geometry.pad_widths.left}, R:{geometry.pad_widths.right})
                </span>
              )}
              {geometry.was_cropped && geometry.crop_bounds && (
                <span className="font-medium text-status-warning">
                  {" "}
                  · Center Crop [r {geometry.crop_bounds.row_start}:{geometry.crop_bounds.row_end}, c {geometry.crop_bounds.col_start}:{geometry.crop_bounds.col_end}] (cropped perimeter unrecoverable)
                </span>
              )}
            </div>
            <div>
              <span className="font-medium text-ink">Orientation &amp; Affine: </span>
              {geometry.orientation_note}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
