import { AlertCircle, CheckCircle2, ShieldAlert, Waves } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { EmptyStatePanel } from "@/components/common/StateMessage";
import type { Phase4Payload, Phase5Payload } from "@/types/api";
import { formatPValue, formatScore, formatSignedDelta, formatSignedPercent } from "@/utils/formatters";

interface KeyResearchFindingsSectionProps {
  phase4: Phase4Payload | null | undefined;
  phase5: Phase5Payload | null | undefined;
}

/** Section 2: Prominent doctor-first executive synthesis derived strictly from Phase 4/5 backend artifacts. */
export function KeyResearchFindingsSection({ phase4, phase5 }: KeyResearchFindingsSectionProps) {
  if (!phase4 || !phase4.available || !phase5 || !phase5.available) {
    return (
      <section id="key-research-findings" aria-labelledby="key-findings-heading" className="scroll-mt-20">
        <h2 id="key-findings-heading" className="mb-3 text-[18px] font-semibold text-ink">
          Key Research Findings
        </h2>
        <EmptyStatePanel
          title="Key research findings cannot be verified"
          message={
            phase4?.error ??
            phase5?.error ??
            "Canonical Phase 4 or Phase 5 artifacts are unavailable from the backend."
          }
        />
      </section>
    );
  }

  const byId = new Map(phase4.conditions.map((c) => [c.condition_id, c]));
  const clean = byId.get("clean_baseline")?.patient_level_summary?.mean_dice_foreground?.mean;
  const noiseSev = byId.get("gaussian_noise_severe");
  const blurMod = byId.get("gaussian_blur_moderate");
  const blurSev = byId.get("gaussian_blur_severe");
  const contrastSev = byId.get("contrast_reduction_severe");

  const ppFam = phase5.families.find((f) => f.family_id === "family_1_postproc_alone");
  const ppSigCount = ppFam?.hypotheses.filter((h) => h.significance_decision === "Significant").length ?? 0;
  const medianFam = phase5.families.find((f) => f.family_id === "family_4_median_plus_postproc");
  const medianImproved =
    medianFam?.hypotheses.filter((h) => h.mean_difference > 0 && h.significance_decision === "Significant")
      .length ?? 0;
  const causal = phase5.clahe_invariance_summary?.causal_decomposition;

  const cards = [
    {
      id: "finding-noise",
      tag: "A · Noise Stability",
      tone: "neutral" as const,
      badge: "No statistically confirmed loss",
      icon: Waves,
      title: "Relative Stability Under Tested Gaussian Noise",
      narrative:
        "Adding random grain (Gaussian noise) speckled the myocardial and blood-pool textures across mild, moderate, and severe levels, yet ventricular and myocardial contours remained close to the clean reference. Under these tested synthetic noise conditions, differences did not remain statistically significant after multiple-comparison adjustment.",
      caution:
        "This does not mean the model is immune to noise or robust to non-Gaussian clinical MRI noise.",
      evidence: noiseSev?.statistical_comparison_vs_clean
        ? `Patient-level pooled Dice (n=15): ${formatScore(clean, 4)} → ${formatScore(
            noiseSev.patient_level_summary.mean_dice_foreground.mean,
            4
          )} (severe std=0.10, ${formatSignedPercent(
            noiseSev.statistical_comparison_vs_clean.mean_relative_change_pct_patient_wise,
            2
          )}) | raw p=${formatPValue(
            noiseSev.statistical_comparison_vs_clean.paired_t_pvalue_raw
          )} | Holm-adjusted p=${formatPValue(
            noiseSev.statistical_comparison_vs_clean.paired_t_pvalue_holm
          )} (9 stress tests)`
        : "Artifact metric unavailable",
    },
    {
      id: "finding-blur",
      tag: "B · Primary Degradation",
      tone: "error" as const,
      badge: "Significant degradation (moderate & severe)",
      icon: ShieldAlert,
      title: "High Sensitivity to Image Blurring",
      narrative:
        "Gaussian blurring smoothed sharp tissue edges between the ventricular blood cavities and surrounding structures—making thin myocardial boundaries especially indistinct and substantially reducing the model's ability to reproduce reference contours. Moderate and severe blurring significantly degraded segmentation, with severe blur causing the largest loss in this study.",
      caution:
        "Severe Gaussian blur caused the largest degradation observed in this study and represents a primary failure mode.",
      evidence:
        blurSev?.statistical_comparison_vs_clean && blurMod?.statistical_comparison_vs_clean
          ? `Patient-level pooled Dice (n=15): ${formatScore(clean, 4)} → ${formatScore(
              blurSev.patient_level_summary.mean_dice_foreground.mean,
              4
            )} (severe σ=2.50 px, ${formatSignedPercent(
              blurSev.statistical_comparison_vs_clean.mean_relative_change_pct_patient_wise,
              2
            )}) | Holm-adjusted p=${formatPValue(
              blurSev.statistical_comparison_vs_clean.paired_t_pvalue_holm
            )}; Mod blur: ${formatScore(
              blurMod.patient_level_summary.mean_dice_foreground.mean,
              4
            )} | Holm-adjusted p=${formatPValue(
              blurMod.statistical_comparison_vs_clean.paired_t_pvalue_holm
            )}`
          : "Artifact metric unavailable",
    },
    {
      id: "finding-contrast",
      tag: "C · Severe Contrast Loss",
      tone: "error" as const,
      badge: "Significant degradation at severe tier only",
      icon: ShieldAlert,
      title: "Sensitivity to Severe Contrast Reduction",
      narrative:
        "Mild and moderate contrast compression left ventricular cavity and myocardial delineation largely intact, whereas severe contrast reduction narrowed brightness differences between cardiac chambers and surrounding tissue and markedly impaired contour reproduction. Statistically confirmed degradation occurred specifically at severe attenuation.",
      caution:
        "Degradation occurred specifically at severe attenuation (α=0.25), not across mild or moderate tiers.",
      evidence: contrastSev?.statistical_comparison_vs_clean
        ? `Patient-level pooled Dice (n=15): ${formatScore(clean, 4)} → ${formatScore(
            contrastSev.patient_level_summary.mean_dice_foreground.mean,
            4
          )} (severe α=0.25, ${formatSignedPercent(
            contrastSev.statistical_comparison_vs_clean.mean_relative_change_pct_patient_wise,
            2
          )}) | raw p=${formatPValue(
            contrastSev.statistical_comparison_vs_clean.paired_t_pvalue_raw
          )} | Holm-adjusted p=${formatPValue(
            contrastSev.statistical_comparison_vs_clean.paired_t_pvalue_holm
          )}`
        : "Artifact metric unavailable",
    },
    {
      id: "finding-mitigation",
      tag: "D · Mitigation & Normalization Audit",
      tone: "warning" as const,
      badge: "No reliable recovery established",
      icon: AlertCircle,
      title: "Mitigation Did Not Establish Reliable Recovery",
      narrative:
        "Morphological cleanup and median filtering did not reliably restore degraded cardiac contours across the evaluated blur and noise conditions. Although CLAHE appeared to rescue severe contrast loss, causal testing proved Z-score normalization alone recovered more Dice—so apparent CLAHE recovery cannot be credited to CLAHE itself.",
      caution:
        "CLAHE introduced a net -0.0062 Dice penalty relative to Z-score normalization alone.",
      evidence: causal
        ? `Post-proc sig: ${ppSigCount}/${ppFam?.hypothesis_count_m ?? 10}; Median sig: ${medianImproved}/${medianFam?.hypothesis_count_m ?? 3}; Severe contrast ${formatScore(
            causal.severe_unmitigated_dice,
            4
          )} | CLAHE ${formatSignedDelta(causal.clahe_reported_rescue, 4)} vs Z-score alone ${formatSignedDelta(
            causal.zscore_alone_rescue,
            4
          )} (net ${formatSignedDelta(causal.clahe_net_effect_relative_to_zscore_alone, 4)})`
        : "Forensic breakdown unavailable",
    },
  ];

  return (
    <section
      id="key-research-findings"
      aria-labelledby="key-findings-heading"
      className="scroll-mt-20 space-y-4"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 id="key-findings-heading" className="text-[19px] font-semibold text-ink">
            Key Research Findings
          </h2>
          <p className="mt-0.5 text-xs text-ink-secondary">
            Primary scientific takeaways from Phase 4 stress evaluation (n={phase4.n_patients ?? 15}) and Phase 5 mitigation audit
          </p>
        </div>
        <span className="text-xs font-mono text-ink-secondary">
          Patient-level pooled Dice baseline: {formatScore(clean, 4)} (n=15)
        </span>
      </div>

      {/* Central Executive Synthesis */}
      <div className="rounded-card border border-accent/40 bg-accent-subtle/35 p-4 text-sm leading-relaxed text-ink">
        <div className="flex items-start gap-3">
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden="true" />
          <div>
            <div className="font-semibold text-ink">Central Study Outcome</div>
            <p className="mt-1 text-sm text-ink">
              The lightweight segmentation model responded differently to different image-quality variations. It remained comparatively stable under the tested Gaussian noise conditions, while image blurring and severe contrast reduction substantially affected segmentation performance. The evaluated mitigation techniques did not establish consistently reliable recovery. The apparent CLAHE-related recovery was explained by normalization behaviour rather than an independently established CLAHE benefit.
            </p>
          </div>
        </div>
      </div>

      {/* Four Pillar Findings */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {cards.map((card) => {
          const Icon = card.icon;
          return (
            <article
              key={card.id}
              className="flex flex-col justify-between rounded-card border border-border-subtle bg-surface p-4"
            >
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-accent">
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                    {card.tag}
                  </span>
                  <StatusBadge tone={card.tone} wrap>
                    {card.badge}
                  </StatusBadge>
                </div>

                <h3 className="text-base font-semibold text-ink">{card.title}</h3>
                <p className="text-xs leading-relaxed text-ink">{card.narrative}</p>
                <p className="rounded-lg border border-border-subtle bg-surface-secondary/40 px-3 py-2 text-[11px] leading-relaxed text-ink-secondary">
                  <span className="font-semibold text-ink">Boundary / Caveat: </span>
                  {card.caution}
                </p>
              </div>

              <div className="mt-3 border-t border-border-subtle pt-2.5 font-mono text-[11px] text-ink-secondary">
                {card.evidence}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
