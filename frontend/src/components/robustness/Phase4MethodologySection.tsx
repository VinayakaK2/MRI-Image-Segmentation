import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { OverviewResponse, Phase4Payload } from "@/types/api";
import { findCanonicalCheckpoint, shortenSha256 } from "@/utils/formatters";

interface Phase4MethodologySectionProps {
  overview: OverviewResponse | undefined;
  phase4: Phase4Payload | null | undefined;
}

const STUDY_LIMITATIONS = [
  "These are controlled synthetic image-quality variations.",
  "They do not establish robustness to every real-world MRI acquisition artifact.",
  "This is a 2D slice-based segmentation model, not a 3D segmentation model.",
  "Results do not establish clinical or diagnostic validation.",
];

/** Section J: Expandable Phase 4 methodology specification and explicit scientific limitations. */
export function Phase4MethodologySection({
  overview,
  phase4,
}: Phase4MethodologySectionProps) {
  const [expanded, setExpanded] = useState(false);

  const canonical = (overview ? findCanonicalCheckpoint(overview.checkpoints) : null) ?? undefined;
  const conditions = phase4?.available ? phase4.conditions : [];

  return (
    <section
      aria-labelledby="phase4-methodology-heading"
      className="space-y-4 border-t border-border-subtle/80 pt-6"
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-4 rounded-2xl border border-border-subtle/85 bg-surface px-6 py-4 text-left transition-colors hover:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
      >
        <div className="flex items-center gap-3">
          {expanded ? (
            <ChevronDown className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          )}
          <div>
            <h2 id="phase4-methodology-heading" className="text-base font-semibold text-ink">
              Methodology &amp; Limitations
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Frozen checkpoint configuration, ACDC cohort protocol, corruption parameters, aggregation rules, and scope limits
            </p>
          </div>
        </div>
        <StatusBadge tone="neutral">{expanded ? "Hide" : "Expand"}</StatusBadge>
      </button>

      {expanded && (
        <div className="space-y-6 rounded-2xl border border-border-subtle/85 bg-surface p-6 text-xs leading-relaxed text-ink-secondary">
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1.5">
              <h3 className="font-semibold text-ink">Frozen Model &amp; Checkpoint</h3>
              <p>
                Evaluated on the frozen {overview?.model.architecture ?? "LightweightUNet2D"} 2D U-Net (
                {canonical
                  ? `checkpoint ${canonical.checkpoint_id}, best epoch ${canonical.best_epoch ?? 44} of ${canonical.epochs_completed}`
                  : "50-epoch training, best epoch 44"}
                ) with weights unchanged across all experiments.
              </p>
              {canonical && (
                <p className="font-mono text-[11px] text-ink">
                  SHA-256: {shortenSha256(canonical.verified_sha256 ?? canonical.expected_sha256, 16)}
                </p>
              )}
            </div>

            <div className="space-y-1.5">
              <h3 className="font-semibold text-ink">ACDC Cohort &amp; Phase</h3>
              <p>
                End-Diastole (ED) short-axis cardiac MRI slices from{" "}
                {overview?.dataset.test_patient_count ?? phase4?.n_patients ?? 15} held-out ACDC test patients (
                {overview?.dataset.test_slice_count ?? phase4?.total_test_slices ?? 131} ED slices total), resized/padded to 256×256 model input.
              </p>
            </div>

            <div className="space-y-1.5">
              <h3 className="font-semibold text-ink">Evaluation &amp; Metric Aggregation</h3>
              <p>
                Patient-level pooled Dice and IoU pool predicted and reference voxels across each patient&apos;s ED volume before computing per-class RV, MYO, LV overlap and averaging foreground classes across 15 patients.
              </p>
            </div>

            <div className="space-y-1.5">
              <h3 className="font-semibold text-ink">Statistical Testing</h3>
              <p>
                Primary comparisons use two-tailed paired Student&apos;s t-tests (n=15, df=14) with family-local Holm-Bonferroni correction across the 9 Phase 4 stress conditions, alongside Wilcoxon signed-rank sensitivity checks.
              </p>
            </div>
          </div>

          {/* Registered Synthetic Corruption Parameters */}
          <div className="border-t border-border-subtle/70 pt-4 space-y-2">
            <h3 className="font-semibold text-ink">
              Controlled Synthetic Corruption Parameters
            </h3>
            {conditions.length > 0 ? (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {conditions
                  .filter((c) => c.condition_id !== "clean_baseline")
                  .map((cond) => (
                    <div
                      key={cond.condition_id}
                      className="flex justify-between gap-2 rounded-lg bg-surface-secondary/35 px-3 py-1.5 font-mono text-[11px]"
                    >
                      <span className="text-ink">{cond.display_name}</span>
                      <span className="text-ink-secondary">
                        {cond.param_value} {cond.units}
                      </span>
                    </div>
                  ))}
              </div>
            ) : (
              <p className="font-mono text-[11px]">
                Contrast Reduction canonical factors: Mild alpha 0.75 · Moderate alpha 0.50 · Severe alpha 0.25.
              </p>
            )}
          </div>

          {/* Mandatory Limitations */}
          <div className="border-t border-border-subtle/70 pt-4 space-y-2">
            <h3 className="font-semibold text-ink">Scope &amp; Limitations</h3>
            <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {STUDY_LIMITATIONS.map((lim) => (
                <li key={lim} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-status-warning" aria-hidden="true" />
                  <span>{lim}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
