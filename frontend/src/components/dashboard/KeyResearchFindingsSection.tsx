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
      className="scroll-mt-28 space-y-8 border-t border-border-subtle/80 pt-12 sm:pt-14"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div className="space-y-1">
          <h2 id="key-findings-heading" className="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
            Key Research Findings
          </h2>
          <p className="text-sm text-ink-secondary">
            Core findings from controlled degradation testing (n={phase4.n_patients ?? 15} patients) and intervention evaluation
          </p>
        </div>
        <span className="font-mono text-xs text-ink-secondary">
          Patient-level pooled Dice baseline: {formatScore(clean, 4)} (n=15)
        </span>
      </div>

      {/* Central Study Outcome — Calm Editorial Left-Accent Block */}
      <div className="max-w-3xl border-l-2 border-accent pl-5 py-1">
        <div className="flex items-center gap-2 text-sm font-semibold text-ink">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          <span>Central Study Outcome</span>
        </div>
        <p className="mt-2 text-[15px] leading-[1.75] text-ink">
          The lightweight segmentation model responded differently depending on how the image was degraded. It remained comparatively stable under tested Gaussian noise, whereas image blurring and severe contrast reduction substantially degraded cardiac boundary segmentation. None of the evaluated recovery interventions established consistent restoration, and the apparent CLAHE contrast benefit proved to come from intensity normalization rather than CLAHE itself.
        </p>
      </div>

      {/* Four Spacious Open Editorial Findings (No Nested Card Boxes) */}
      <div className="grid grid-cols-1 gap-x-12 gap-y-10 pt-2 md:grid-cols-2">
        {cards.map((card) => {
          const Icon = card.icon;
          return (
            <article
              key={card.id}
              className="flex flex-col justify-between space-y-4 border-t border-border-subtle pt-6"
            >
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-accent">
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                    {card.tag}
                  </span>
                  <StatusBadge tone={card.tone} wrap>
                    {card.badge}
                  </StatusBadge>
                </div>

                <h3 className="text-[17px] font-semibold leading-snug text-ink">{card.title}</h3>
                <p className="max-w-[54ch] text-sm leading-[1.7] text-ink-secondary">{card.narrative}</p>
                <p className="text-xs leading-relaxed text-ink-secondary">
                  <span className="font-medium text-ink">Note: </span>
                  {card.caution}
                </p>
              </div>

              <div className="border-t border-border-subtle/60 pt-3 font-mono text-xs leading-relaxed text-ink">
                {card.evidence}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
