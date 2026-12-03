import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import { ExperimentOverviewTable } from "@/components/dashboard/ExperimentOverviewTable";
import { OverviewMriTile } from "@/components/dashboard/OverviewMriTile";
import { PerformanceComparisonChart } from "@/components/dashboard/PerformanceComparisonChart";
import { REPRESENTATIVE_SLICE, useRepresentativeMri } from "@/hooks/use-representative-mri";
import type { CorruptionSpec, ExperimentsResponse } from "@/types/api";
import {
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatSignedPercent,
  formatStatisticalOutcome,
} from "@/utils/formatters";

interface RobustnessNarrativeSectionProps {
  experiments: ExperimentsResponse;
  backendReady: boolean;
}

const CORRUPTION_PROFILES = [
  {
    familyKey: "gaussian_noise",
    title: "Gaussian Noise",
    clinicalMeaning:
      "Additive random intensity grain speckled ventricular blood pools and myocardium, yet anatomical contours remained close to clean scans across mild, moderate, and severe levels with no statistically confirmed degradation after multiple-comparison adjustment.",
    paramPrefix: "noise std",
    emphasized: false,
  },
  {
    familyKey: "gaussian_blur",
    title: "Gaussian Blur",
    clinicalMeaning:
      "Spatial smoothing blurred sharp tissue edges between cardiac chambers and surrounding structures—making thin myocardial boundaries indistinct and markedly lowering contour agreement, with moderate and severe blur causing the largest loss in this study.",
    paramPrefix: "blur σ",
    emphasized: true,
  },
  {
    familyKey: "contrast_reduction",
    title: "Contrast Reduction",
    clinicalMeaning:
      "Mild and moderate contrast compression preserved cardiac boundaries, whereas severe attenuation narrowed intensity separation between blood pools and myocardium and significantly impaired segmentation contours at the severe tier.",
    paramPrefix: "contrast α",
    emphasized: false,
  },
] as const;

type StressPreviewOptionId = "gaussian_blur" | "contrast_reduction" | "gaussian_noise";

const STRESS_PREVIEW_OPTIONS: Array<{
  id: StressPreviewOptionId;
  label: string;
  corruption: CorruptionSpec;
}> = [
  {
    id: "gaussian_blur",
    label: "Severe Blur (σ=2.50 px)",
    corruption: { type: "gaussian_blur", severity: "severe" },
  },
  {
    id: "contrast_reduction",
    label: "Severe Contrast (α=0.25)",
    corruption: { type: "contrast_reduction", severity: "severe" },
  },
  {
    id: "gaussian_noise",
    label: "Severe Noise (std=0.10)",
    corruption: { type: "gaussian_noise", severity: "severe" },
  },
];

/** Section 5: Doctor-first Phase 4 Robustness narrative, live visual comparison, chart, and Level-3 stats. */
export function RobustnessNarrativeSection({
  experiments,
  backendReady,
}: RobustnessNarrativeSectionProps) {
  const [selectedPreviewId, setSelectedPreviewId] = useState<StressPreviewOptionId>("gaussian_blur");
  const [showFullPhase4Table, setShowFullPhase4Table] = useState(false);
  const [expandedCardStats, setExpandedCardStats] = useState<string | null>(null);

  const phase4 = experiments.phase4;
  const activeOption =
    STRESS_PREVIEW_OPTIONS.find((opt) => opt.id === selectedPreviewId) ?? STRESS_PREVIEW_OPTIONS[0];

  const cleanVisualQuery = useRepresentativeMri({ type: "clean" }, backendReady);
  const corruptVisualQuery = useRepresentativeMri(activeOption.corruption, backendReady);

  if (!phase4 || !phase4.available || phase4.conditions.length === 0) {
    return (
      <section id="image-quality-robustness" aria-labelledby="robustness-section-heading" className="scroll-mt-20">
        <h2 id="robustness-section-heading" className="mb-3 text-[18px] font-semibold text-ink">
          Image-Quality Robustness (Phase 4)
        </h2>
        <EmptyStatePanel
          title="Phase 4 robustness artifacts unavailable"
          message={phase4?.error ?? "Phase 4 robustness results were not returned by the backend."}
        />
      </section>
    );
  }

  const corruptStage = corruptVisualQuery.data?.preprocessing_stages.find(
    (s) => s.stage_id === "corrupted_input"
  );
  const cleanZStage = cleanVisualQuery.data?.preprocessing_stages.find(
    (s) => s.stage_id === "zscore_normalized"
  );

  return (
    <section
      id="image-quality-robustness"
      aria-labelledby="robustness-section-heading"
      className="scroll-mt-20 space-y-5"
    >
      <div>
        <h2 id="robustness-section-heading" className="text-[18px] font-semibold text-ink">
          Image-Quality Robustness (Phase 4 Stress Evaluation)
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
          Image blurring and severe contrast reduction disrupted cardiac boundary delineation far more than additive Gaussian noise. Each synthetic stress level was compared against clean scans using paired two-tailed Student&apos;s t-tests across{" "}
          <strong className="text-ink">n={phase4.n_patients ?? 15} patients</strong> (df=14), with Holm-Bonferroni adjustment across m=9 stress tests.
        </p>
      </div>

      {/* Three Condition Narrative & Severity Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {CORRUPTION_PROFILES.map((profile) => {
          const conditions = phase4.conditions.filter((c) => c.family === profile.familyKey);
          const severeCond =
            conditions.find((c) => c.severity === "severe") ?? conditions[conditions.length - 1];
          const severeComp = severeCond?.statistical_comparison_vs_clean;
          const severeOutcome = severeComp
            ? formatStatisticalOutcome(severeComp.significance_decision, severeComp.mean_difference)
            : null;
          const isOpen = expandedCardStats === profile.familyKey;

          return (
            <article
              key={profile.familyKey}
              className={`flex flex-col justify-between rounded-card border bg-surface p-4 ${
                profile.emphasized ? "border-status-error/50" : "border-border-subtle"
              }`}
            >
              <div className="space-y-3">
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-base font-semibold text-ink">{profile.title}</h3>
                    {profile.emphasized && (
                      <StatusBadge tone="error">Largest Degradation</StatusBadge>
                    )}
                  </div>
                  {severeOutcome && (
                    <div>
                      <StatusBadge tone={severeOutcome.tone} wrap>
                        Severe: {severeOutcome.label}
                      </StatusBadge>
                    </div>
                  )}
                </div>

                {/* Level 1: Anatomical Meaning */}
                <p className="text-xs leading-relaxed text-ink">{profile.clinicalMeaning}</p>

                {/* Level 2: Exact Severity Breakdown (Mild / Moderate / Severe) */}
                <div className="space-y-1.5 rounded-xl border border-border-subtle bg-surface-secondary/40 p-3">
                  <div className="text-[11px] font-semibold text-ink-secondary">
                    Patient-level pooled Dice (n=15) across severity tiers
                  </div>
                  {conditions.map((cond) => {
                    const comp = cond.statistical_comparison_vs_clean;
                    const p3d = cond.patient_level_summary?.mean_dice_foreground?.mean;
                    const outcome = comp
                      ? formatStatisticalOutcome(comp.significance_decision, comp.mean_difference)
                      : null;

                    return (
                      <div
                        key={cond.condition_id}
                        className="border-t border-border-subtle/70 pt-1.5 first:border-t-0 first:pt-0 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-2 font-medium text-ink">
                          <span className="capitalize">
                            {cond.severity}{" "}
                            <span className="font-normal text-ink-secondary">
                              ({profile.paramPrefix}={cond.param_value}
                              {cond.units === "pixels" ? " px" : ""})
                            </span>
                          </span>
                          <span className="font-mono">
                            {formatScore(p3d, 4)}{" "}
                            {comp && (
                              <span className="text-ink-secondary">
                                ({formatSignedDelta(comp.mean_difference, 4)}
                                {cond.severity === "severe" &&
                                comp.mean_relative_change_pct_patient_wise != null
                                  ? `, ${formatSignedPercent(
                                      comp.mean_relative_change_pct_patient_wise,
                                      2
                                    )}`
                                  : ""}
                                )
                              </span>
                            )}
                          </span>
                        </div>
                        {comp && (
                          <div className="mt-0.5 flex flex-wrap justify-between gap-1 text-[10px] text-ink-secondary">
                            <span className="font-mono">
                              raw p={formatPValue(comp.paired_t_pvalue_raw)} · Holm-adj. p={formatPValue(comp.paired_t_pvalue_holm)}
                            </span>
                            <span>{outcome?.shortLabel}</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Level 3: Expandable Wilcoxon & Slice-Level context */}
              <div className="mt-3 border-t border-border-subtle pt-2.5">
                <button
                  type="button"
                  onClick={() => setExpandedCardStats(isOpen ? null : profile.familyKey)}
                  aria-expanded={isOpen}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  {isOpen ? (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>Slice-level &amp; Wilcoxon sensitivity (df=14)</span>
                </button>

                {isOpen && (
                  <div className="mt-2 space-y-1 text-[11px] text-ink-secondary">
                    {conditions.map((cond) => {
                      const comp = cond.statistical_comparison_vs_clean;
                      const sliceDice = cond.slice_level?.mean_dice_foreground;
                      return (
                        <div key={cond.condition_id} className="font-mono text-[10px]">
                          {cond.severity}: Slice-level Dice (n=131 slices) = {formatScore(sliceDice, 4)}
                          {comp &&
                            ` · Wilcoxon raw p=${formatPValue(comp.wilcoxon_pvalue_raw)}, Holm p=${formatPValue(comp.wilcoxon_pvalue_holm)}`}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </article>
          );
        })}
      </div>

      {/* Real Clean vs Corrupted Visual MRI Comparison */}
      <div className="rounded-card border border-border-subtle bg-surface p-5 space-y-3.5">
        <div className="flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h3 className="text-base font-semibold text-ink">
              Single-Slice Visual Example: Clean vs. Corrupted MRI ({REPRESENTATIVE_SLICE.patientId} · Slice {REPRESENTATIVE_SLICE.sliceIndex})
            </h3>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Side-by-side contour comparison on a single illustrative ED slice — single-slice behavior only, distinct from 15-patient and 131-slice cohort averages above.
            </p>
          </div>

          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Representative corruption selector">
            {STRESS_PREVIEW_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={selectedPreviewId === opt.id}
                onClick={() => setSelectedPreviewId(opt.id)}
                className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  selectedPreviewId === opt.id
                    ? "border-accent bg-accent-subtle text-accent"
                    : "border-border-subtle bg-surface-secondary/50 text-ink-secondary hover:text-ink"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {!backendReady ? (
          <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-4 text-xs text-ink-secondary">
            Clean vs. corrupted MRI comparison requires the local FastAPI backend (`POST /api/v1/inference/segment`).
          </div>
        ) : cleanVisualQuery.isLoading || corruptVisualQuery.isLoading ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2" aria-busy="true">
            <div className="h-64 animate-pulse rounded-xl bg-surface-secondary" />
            <div className="h-64 animate-pulse rounded-xl bg-surface-secondary" />
          </div>
        ) : cleanVisualQuery.isError || corruptVisualQuery.isError || !cleanVisualQuery.data || !corruptVisualQuery.data ? (
          <div className="rounded-xl border border-border-subtle bg-[var(--status-warning-bg)] p-4 text-xs text-status-warning">
            Could not load live representative MRI pair from the backend. Quantitative Phase 4 results remain displayed from canonical artifacts.
          </div>
        ) : (
          <div className="space-y-2.5">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <OverviewMriTile
                title="Clean Reference MRI + Prediction"
                badgeText={
                  cleanVisualQuery.data.metrics
                    ? `Slice Dice ${formatScore(cleanVisualQuery.data.metrics.mean_dice_foreground, 4)}`
                    : undefined
                }
                mode="overlay"
                width={cleanVisualQuery.data.input_preview_model_space.width}
                height={cleanVisualQuery.data.input_preview_model_space.height}
                mriBase64={cleanVisualQuery.data.input_preview_model_space.png_base64}
                maskBase64={cleanVisualQuery.data.model_space_mask.data_base64}
                subtitle={
                  cleanZStage
                    ? `Normalized tensor std = ${cleanZStage.stats.std.toFixed(3)} · Clean contours: RV ${formatScore(
                        cleanVisualQuery.data.metrics?.dice_per_class.rv,
                        3
                      )}, MYO ${formatScore(
                        cleanVisualQuery.data.metrics?.dice_per_class.myo,
                        3
                      )}, LV ${formatScore(cleanVisualQuery.data.metrics?.dice_per_class.lv, 3)}.`
                    : "Clean uncorrupted normalized input slice."
                }
              />

              <OverviewMriTile
                title={`${activeOption.label} + Prediction`}
                badgeText={
                  corruptVisualQuery.data.metrics
                    ? `Slice Dice ${formatScore(corruptVisualQuery.data.metrics.mean_dice_foreground, 4)}`
                    : undefined
                }
                mode="overlay"
                width={corruptVisualQuery.data.input_preview_model_space.width}
                height={corruptVisualQuery.data.input_preview_model_space.height}
                mriBase64={corruptVisualQuery.data.input_preview_model_space.png_base64}
                maskBase64={corruptVisualQuery.data.model_space_mask.data_base64}
                subtitle={
                  corruptStage
                    ? `Corrupted tensor std = ${corruptStage.stats.std.toFixed(3)} (vs ${
                        cleanZStage ? cleanZStage.stats.std.toFixed(3) : "1.000"
                      }) · Contours: RV ${formatScore(
                        corruptVisualQuery.data.metrics?.dice_per_class.rv,
                        3
                      )}, MYO ${formatScore(
                        corruptVisualQuery.data.metrics?.dice_per_class.myo,
                        3
                      )}, LV ${formatScore(corruptVisualQuery.data.metrics?.dice_per_class.lv, 3)}.`
                    : "Corrupted input evaluated under canonical checkpoint."
                }
              />
            </div>

            {selectedPreviewId === "contrast_reduction" && (
              <p className="rounded-lg border border-border-subtle bg-surface-secondary/40 px-3 py-2 text-[11px] text-ink-secondary">
                <strong className="text-ink">Visual inspection note:</strong> Because display previews rescale each slice linearly to `[0, 255]` (`to_unit_interval`), contrast attenuation (`α=0.25`) is visually normalized out in the preview bitmap—illustrating the exact affine-invariance property behind the CLAHE confound—while the actual Z-score tensor range fed to the U-Net shrank 4× (`std = 0.250`) and degraded RV delineation (`0.873 → 0.369` on this slice).
              </p>
            )}
          </div>
        )}
      </div>

      {/* Zero-Based Phase 4 Chart (with verified Patient 3D error bars) */}
      <PerformanceComparisonChart phase4={phase4} />

      {/* Level 3: Expandable Full 10-Condition Phase 4 Table */}
      <div className="rounded-card border border-border-subtle bg-surface p-4">
        <button
          type="button"
          onClick={() => setShowFullPhase4Table((prev) => !prev)}
          aria-expanded={showFullPhase4Table}
          className="inline-flex items-center gap-1.5 text-xs font-semibold text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showFullPhase4Table ? (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          )}
          <span>Inspect Complete Phase 4 Statistical Table (All 10 Conditions, Raw/Holm p, Wilcoxon, 95% CI)</span>
        </button>

        {showFullPhase4Table && (
          <div className="mt-4">
            <ExperimentOverviewTable experiments={experiments} lockedPhase={4} />
          </div>
        )}
      </div>
    </section>
  );
}
