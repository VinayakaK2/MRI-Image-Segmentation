import { Layers } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { GeometryMetadata, PreprocessingStageArtifact } from "@/types/api";

interface PreprocessingInspectionPanelProps {
  stages: PreprocessingStageArtifact[] | undefined;
  geometry: GeometryMetadata | undefined;
}

/** Dedicated inspection panel showing exact backend-captured preprocessing transformations and tensor stats. */
export function PreprocessingInspectionPanel({
  stages,
  geometry,
}: PreprocessingInspectionPanelProps) {
  if (!stages || stages.length === 0) {
    return (
      <section aria-labelledby="preproc-inspection-heading" className="rounded-card border border-border-subtle bg-surface p-4">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 id="preproc-inspection-heading" className="text-base font-semibold text-ink">
              Preprocessing Inspection
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Run segmentation to capture real backend preprocessing intermediates (`pad_or_crop_to_target`, percentile clipping `[0.5%, 99.5%]`, and z-score standardization) without client-side duplication.
            </p>
          </div>
          <StatusBadge tone="neutral">Awaiting Run</StatusBadge>
        </div>
      </section>
    );
  }

  return (
    <section
      aria-labelledby="preproc-inspection-heading"
      className="animate-workstation-enter rounded-card border border-border-subtle bg-surface p-4 space-y-3.5"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="preproc-inspection-heading" className="text-base font-semibold text-ink">
            Preprocessing Inspection ({stages.length} Verified Backend Stages)
          </h2>
          <p className="mt-0.5 text-xs text-ink-secondary">
            Exact sequential outputs captured inside `InferenceService` (pad/crop → sanitize &amp; clip → z-score → tensor)
          </p>
        </div>
        <StatusBadge tone="accent">
          <Layers className="h-3 w-3" aria-hidden="true" />
          <span>Real Float32 Telemetry</span>
        </StatusBadge>
      </div>

      {/* Geometry Transform Record */}
      {geometry && (
        <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 px-3 py-2 text-[11px] text-ink-secondary">
          <span className="font-semibold text-ink">Geometry Record: </span>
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
          <span> · {geometry.orientation_note}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {stages.map((stage) => (
          <article
            key={stage.stage_id}
            className="flex gap-3 rounded-xl border border-border-subtle bg-surface-secondary/30 p-3"
          >
            <div className="flex h-24 w-24 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-[var(--mri-canvas-bg)] p-1">
              <img
                src={`data:image/png;base64,${stage.preview_png_base64}`}
                alt={stage.title}
                width={stage.width}
                height={stage.height}
                className="max-h-full max-w-full object-contain"
                style={{ aspectRatio: `${stage.width} / ${stage.height}` }}
              />
            </div>

            <div className="min-w-0 flex-1 space-y-1 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-1">
                <h3 className="font-semibold text-ink">{stage.title}</h3>
                <span className="font-mono text-[10px] text-ink-secondary">
                  {stage.dtype} [{stage.tensor_shape.join("×")}]
                </span>
              </div>
              <p className="text-[11px] leading-snug text-ink-secondary">{stage.description}</p>

              <dl className="grid grid-cols-2 gap-x-2 gap-y-0.5 pt-1 font-mono text-[10px] text-ink">
                <div>min: {stage.stats.min.toFixed(3)}</div>
                <div>max: {stage.stats.max.toFixed(3)}</div>
                <div>mean: {stage.stats.mean.toFixed(3)}</div>
                <div>std: {stage.stats.std.toFixed(3)}</div>
                {stage.stats.p0_5 !== null && stage.stats.p99_5 !== null && (
                  <div className="col-span-2 text-ink-secondary">
                    p0.5–p99.5: [{stage.stats.p0_5.toFixed(2)}, {stage.stats.p99_5.toFixed(2)}] · NaN/Inf: {stage.stats.non_finite_count}
                  </div>
                )}
              </dl>

              <p className="pt-0.5 text-[10px] text-ink-secondary">{stage.display_mapping_note}</p>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
