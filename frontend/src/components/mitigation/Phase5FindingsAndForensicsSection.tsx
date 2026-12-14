import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  formatConditionDisplayName,
  MITIGATION_FAMILY_META,
  MITIGATION_FAMILY_ORDER,
} from "@/components/mitigation/mitigation-metadata";
import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import type { Phase5Payload } from "@/types/api";
import { formatPValue, formatScore, formatSignedDelta } from "@/utils/formatters";

interface Phase5FindingsAndForensicsSectionProps {
  phase5: Phase5Payload | null | undefined;
  selectedFamilyId: MitigationFamilyId;
  onSelectFamily: (familyId: MitigationFamilyId) => void;
}

/** Sections E & F: Family-Level Research Findings + Standalone CLAHE Forensic Investigation. */
export function Phase5FindingsAndForensicsSection({
  phase5,
  selectedFamilyId,
  onSelectFamily,
}: Phase5FindingsAndForensicsSectionProps) {
  const [forensicsOpen, setForensicsOpen] = useState(false);

  const postprocGroup = phase5?.families.find(
    (f) => f.family_id === "family_1_postproc_alone"
  );
  const claheGroup = phase5?.families.find((f) => f.family_id === "family_2_clahe_alone");
  const clahePlusGroup = phase5?.families.find(
    (f) => f.family_id === "family_3_clahe_plus_postproc"
  );
  const medianPlusGroup = phase5?.families.find(
    (f) => f.family_id === "family_4_median_plus_postproc"
  );

  const bestPostprocBlur = postprocGroup?.hypotheses.find(
    (h) => h.condition_id === "gaussian_blur_severe"
  );
  const claheSevereContrast = claheGroup?.hypotheses.find(
    (h) => h.condition_id === "contrast_reduction_severe"
  );
  const clahePlusSevereContrast = clahePlusGroup?.hypotheses.find(
    (h) => h.condition_id === "contrast_reduction_severe"
  );
  const medianSevereNoise = medianPlusGroup?.hypotheses.find(
    (h) => h.condition_id === "gaussian_noise_severe"
  );

  const inv = phase5?.clahe_invariance_summary;
  const causal = inv?.causal_decomposition;

  const postprocHolmSigCount =
    postprocGroup?.hypotheses.filter((h) => h.significance_decision === "Significant").length ?? 0;
  const medianHolmSigCount =
    medianPlusGroup?.hypotheses.filter((h) => h.significance_decision === "Significant").length ??
    0;

  return (
    <div className="space-y-12">
      {/* SECTION E — Family-Level Research Findings */}
      <section aria-labelledby="phase5-family-findings-heading" className="space-y-5">
        <div className="max-w-3xl space-y-1.5">
          <h2 id="phase5-family-findings-heading" className="text-xl font-semibold text-ink">
            Family-Level Research Findings
          </h2>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Summary of canonical Phase 5 evidence across all four intervention families using
            family-local Holm-Bonferroni correction (n=15 held-out patients).
          </p>
        </div>

        <div className="divide-y divide-border-subtle/70 rounded-2xl border border-border-subtle/85 bg-surface">
          {MITIGATION_FAMILY_ORDER.map((familyId) => {
            const meta = MITIGATION_FAMILY_META[familyId];
            const isSelected = selectedFamilyId === familyId;

            let metricHighlight = "Canonical artifact unavailable";
            let statDetail = "";
            let clinicalInterpretation = meta.outcomeSummary;
            let badgeText = "Not significant (Holm)";
            let badgeTone: "neutral" | "warning" | "error" = "neutral";

            if (familyId === "family_1_postproc_alone" && postprocGroup && bestPostprocBlur) {
              metricHighlight = `${postprocHolmSigCount}/${postprocGroup.hypothesis_count_m} family-local Holm significant · Best severe-blur Dice change: ${formatSignedDelta(
                bestPostprocBlur.mean_difference,
                4
              )}`;
              statDetail = `Raw p = ${bestPostprocBlur.paired_t_pvalue_raw.toExponential(
                4
              )} · Holm p = ${bestPostprocBlur.paired_t_pvalue_holm.toExponential(4)}`;
              clinicalInterpretation =
                "Small positive changes were observed in some conditions, but statistically established recovery was not demonstrated.";
              badgeText = `${postprocHolmSigCount}/${postprocGroup.hypothesis_count_m} Holm-significant`;
              badgeTone = "neutral";
            } else if (familyId === "family_2_clahe_alone" && claheSevereContrast) {
              metricHighlight = `Apparent severe-contrast gain: ${formatSignedDelta(
                causal?.clahe_reported_rescue ?? claheSevereContrast.mean_difference,
                4
              )} · Net independent CLAHE effect vs. Z-score alone: ${formatSignedDelta(
                causal?.clahe_net_effect_relative_to_zscore_alone ?? null,
                4
              )}`;
              statDetail = `Reported Holm p = ${formatPValue(
                claheSevereContrast.paired_t_pvalue_holm
              )} (confounded by Z-score normalization)`;
              clinicalInterpretation =
                "The apparent improvement cannot be independently attributed to CLAHE; per-slice Z-score normalization alone explains the observed recovery.";
              badgeText = "Attribution-confounded";
              badgeTone = "warning";
            } else if (familyId === "family_3_clahe_plus_postproc" && clahePlusSevereContrast) {
              metricHighlight = `${clahePlusGroup?.hypothesis_count_m ?? 3} hypotheses · Best severe-contrast gain: ${formatSignedDelta(
                clahePlusSevereContrast.mean_difference,
                4
              )}`;
              statDetail = `Raw p = ${clahePlusSevereContrast.paired_t_pvalue_raw.toExponential(
                4
              )} · Holm p = ${clahePlusSevereContrast.paired_t_pvalue_holm.toExponential(4)}`;
              clinicalInterpretation =
                "An improvement was observed in the combined pipeline under severe contrast attenuation, though the CLAHE normalization-attribution caveat still applies.";
              badgeText = "Combined gain (attribution caveat)";
              badgeTone = "warning";
            } else if (familyId === "family_4_median_plus_postproc" && medianPlusGroup && medianSevereNoise) {
              metricHighlight = `${medianHolmSigCount}/${medianPlusGroup.hypothesis_count_m} established improvements · Severe-noise Dice change: ${formatSignedDelta(
                medianSevereNoise.mean_difference,
                4
              )}`;
              statDetail = `Raw p = ${medianSevereNoise.paired_t_pvalue_raw.toFixed(
                5
              )} · Holm p = ${medianSevereNoise.paired_t_pvalue_holm.toFixed(1)}`;
              clinicalInterpretation =
                "The tested median-filtering configurations did not establish meaningful recovery over the unmitigated noisy baseline.";
              badgeText = `${medianHolmSigCount}/${medianPlusGroup.hypothesis_count_m} improvements`;
              badgeTone = "neutral";
            }

            return (
              <div
                key={familyId}
                className={`p-5 transition-colors sm:p-6 ${
                  isSelected ? "bg-surface-secondary/20" : ""
                }`}
              >
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div className="max-w-3xl space-y-2">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        onClick={() => onSelectFamily(familyId)}
                        className="text-left text-base font-semibold text-ink hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                      >
                        {meta.fullName}
                      </button>
                      <StatusBadge tone={badgeTone}>
                        <span>{badgeText}</span>
                      </StatusBadge>
                    </div>

                    <p className="text-sm leading-relaxed text-ink-secondary">
                      {clinicalInterpretation}
                    </p>

                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-ink">
                      <span>{metricHighlight}</span>
                      {statDetail && <span className="text-ink-secondary">{statDetail}</span>}
                    </div>
                  </div>

                  {!isSelected && (
                    <button
                      type="button"
                      onClick={() => onSelectFamily(familyId)}
                      className="shrink-0 self-start rounded-xl border border-border-subtle bg-surface px-3 py-1.5 text-xs font-medium text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      Inspect sequence
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* SECTION F — Standalone CLAHE Forensic Investigation */}
      <section
        aria-labelledby="clahe-forensic-heading"
        className="space-y-6 rounded-2xl border border-amber-500/35 bg-surface p-6 sm:p-8"
      >
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div className="max-w-3xl space-y-2">
            <span className="inline-block text-xs font-semibold uppercase tracking-wider text-amber-600 dark:text-amber-400">
              Normalization-Invariance Forensic Finding
            </span>
            <h2 id="clahe-forensic-heading" className="text-xl font-semibold text-ink">
              Investigating the Apparent CLAHE Improvement
            </h2>
            <p className="text-sm leading-relaxed text-ink-secondary">
              The experiment initially showed a large apparent recovery when CLAHE was applied to
              severely contrast-attenuated MRI slices. However, a stage-by-stage forensic audit
              revealed that standard per-slice Z-score normalization inside the preprocessing pipeline
              already removed linear contrast scaling prior to CLAHE — and Z-score normalization
              alone achieved a higher Dice score than CLAHE.
            </p>
          </div>
          <StatusBadge tone="warning">
            <span>Attribution-Confounded</span>
          </StatusBadge>
        </div>

        {/* 4-Step Causal Decomposition */}
        {causal ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4">
              <div className="text-xs font-medium text-ink-secondary">
                1. Severe Contrast Without Mitigation
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatScore(causal.severe_unmitigated_dice, 4)}
              </div>
              <div className="mt-1 text-xs text-ink-secondary">
                Drop vs. clean ({formatScore(causal.clean_baseline_dice, 4)}):{" "}
                {formatSignedDelta(-causal.unmitigated_drop, 4)}
              </div>
            </div>

            <div className="rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4">
              <div className="text-xs font-medium text-ink-secondary">
                2. CLAHE-Reported Improvement
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatSignedDelta(causal.clahe_reported_rescue, 4)}
              </div>
              <div className="mt-1 text-xs text-ink-secondary">
                Apparent mitigated Dice:{" "}
                {formatScore(causal.severe_unmitigated_dice + causal.clahe_reported_rescue, 4)}
              </div>
            </div>

            <div className="rounded-xl border border-accent/40 bg-accent-subtle/25 p-4">
              <div className="text-xs font-medium text-ink-secondary">
                3. Z-Score Normalization Alone
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatSignedDelta(causal.zscore_alone_rescue, 4)}
              </div>
              <div className="mt-1 text-xs text-ink-secondary">
                Full restoration to {formatScore(causal.clean_baseline_dice, 4)} without CLAHE
              </div>
            </div>

            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
              <div className="text-xs font-medium text-ink-secondary">
                4. Independent Net CLAHE Effect
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-ink tabular-nums">
                {formatSignedDelta(causal.clahe_net_effect_relative_to_zscore_alone, 4)}
              </div>
              <div className="mt-1 text-xs text-ink-secondary">
                Penalty relative to Z-score re-normalization alone
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-ink-secondary">
            Causal decomposition summary unavailable in backend payload.
          </p>
        )}

        <blockquote className="rounded-xl border-l-4 border-amber-500 bg-surface-secondary/30 px-4 py-3 text-sm leading-relaxed text-ink">
          &ldquo;The observed recovery cannot be credited to CLAHE alone. Z-score normalization
          explains the apparent improvement, and CLAHE did not demonstrate an independent positive
          effect.&rdquo;
        </blockquote>

        {/* Expandable Technical Forensic Evidence */}
        <div className="border-t border-border-subtle/70 pt-4">
          <button
            type="button"
            aria-expanded={forensicsOpen}
            onClick={() => setForensicsOpen((v) => !v)}
            className="flex items-center gap-2 text-xs font-semibold text-ink hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {forensicsOpen ? (
              <ChevronDown className="h-4 w-4" aria-hidden="true" />
            ) : (
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            )}
            <span>Technical Forensic Audit &amp; Stage Equivalence Evidence</span>
          </button>

          {forensicsOpen && (
            <div className="mt-4 space-y-4 text-xs">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {inv?.stage_C_vs_D_unit_interval && (
                  <div className="rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4 space-y-2">
                    <div className="font-semibold text-ink">
                      Stage C vs. Stage D (Pre-CLAHE Unit-Interval Inputs)
                    </div>
                    <dl className="space-y-1 font-mono text-[11px]">
                      <div className="flex justify-between gap-2">
                        <dt className="text-ink-secondary">max_absolute_difference:</dt>
                        <dd className="text-ink">
                          {String(inv.stage_C_vs_D_unit_interval.max_absolute_difference)}
                        </dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-ink-secondary">mean_absolute_difference:</dt>
                        <dd className="text-ink">
                          {inv.stage_C_vs_D_unit_interval.mean_absolute_difference.toExponential(4)}
                        </dd>
                      </div>
                    </dl>
                    <p className="text-xs leading-relaxed text-ink-secondary">
                      {inv.stage_C_vs_D_unit_interval.scientific_interpretation}
                    </p>
                  </div>
                )}

                {inv?.stage_E_vs_F_clahe_output && (
                  <div className="rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4 space-y-2">
                    <div className="font-semibold text-ink">
                      Stage E vs. Stage F (CLAHE Output Equivalence)
                    </div>
                    <dl className="space-y-1 font-mono text-[11px]">
                      <div className="flex justify-between gap-2">
                        <dt className="text-ink-secondary">max_absolute_difference:</dt>
                        <dd className="text-ink">
                          {inv.stage_E_vs_F_clahe_output.max_absolute_difference.toFixed(1)}
                        </dd>
                      </div>
                      <div className="flex justify-between gap-2">
                        <dt className="text-ink-secondary">prediction_pixel_agreement:</dt>
                        <dd className="text-ink">
                          {inv.stage_E_vs_F_clahe_output.prediction_pixel_agreement_mean_pct.toFixed(
                            1
                          )}
                          %
                        </dd>
                      </div>
                    </dl>
                    <p className="text-xs leading-relaxed text-ink-secondary">
                      {inv.stage_E_vs_F_clahe_output.scientific_interpretation}
                    </p>
                  </div>
                )}
              </div>

              {phase5?.negative_controls && phase5.negative_controls.length > 0 && (
                <div className="space-y-2 rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4">
                  <div className="font-semibold text-ink">
                    Off-Target Preprocessing Negative Controls (Clean, Noise, Blur)
                  </div>
                  <p className="text-ink-secondary">
                    Evaluating CLAHE on uncorrupted or noisy images resulted in slight score
                    reductions relative to the unmitigated condition (e.g., Clean + CLAHE{" "}
                    {formatSignedDelta(phase5.negative_controls[0]?.delta_dice_mean, 4)}), reinforcing
                    that CLAHE is not a generally safe default filter.
                  </p>
                  <div className="flex flex-wrap gap-2 pt-1">
                    {phase5.negative_controls.slice(0, 5).map((nc) => (
                      <span
                        key={`${nc.intervention_arm}-${nc.condition_id}`}
                        className="rounded-lg border border-border-subtle/70 bg-surface px-2.5 py-1 font-mono text-[11px] text-ink"
                      >
                        {formatConditionDisplayName(nc.condition_id).split(" (")[0]} ·{" "}
                        {nc.intervention_arm.split(" (")[0]}:{" "}
                        {formatSignedDelta(nc.delta_dice_mean, 4)}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div className="text-[11px] text-ink-secondary">
                Canonical source artifact: <code className="font-mono">{phase5?.experiment_id ?? "phase5_validation_locked_mitigation"}</code> · Scope limited to this tested preprocessing/inference pipeline (does not claim CLAHE is universally harmful in clinical scanners).
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
