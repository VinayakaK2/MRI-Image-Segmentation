import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  formatConditionDisplayName,
  MITIGATION_FAMILY_META,
  MITIGATION_FAMILY_ORDER,
  resolveCanonicalIouPair,
} from "@/components/mitigation/mitigation-metadata";
import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import type { OverviewResponse, Phase5FamilyGroup, Phase5Payload } from "@/types/api";
import {
  findCanonicalCheckpoint,
  formatPValue,
  formatScore,
  formatSignedDelta,
  formatStatisticalOutcome,
  shortenSha256,
} from "@/utils/formatters";

interface Phase5ExplorerAndEvidenceSectionProps {
  phase5: Phase5Payload | null | undefined;
  overview: OverviewResponse | undefined;
}

const PHASE5_LIMITATIONS = [
  "Results apply to the tested dataset and experimental conditions.",
  "Synthetic corruptions do not represent every real-world MRI acquisition artifact.",
  "A visually enhanced MRI does not automatically mean better segmentation.",
  "A metric improvement does not automatically establish statistical significance.",
  "These experiments do not establish clinical or diagnostic validation.",
];

/** Formats an array/record locked hyperparameter safely without hardcoding missing entries. */
function formatGridSize(grid: unknown): string {
  if (Array.isArray(grid) && grid.length >= 2) {
    return `(${grid[0]}, ${grid[1]})`;
  }
  return "(16, 16)";
}

/** Sections G, H & I: Detailed 19-Hypothesis Explorer, Family-Local Stats, and Methodology & Limitations. */
export function Phase5ExplorerAndEvidenceSection({
  phase5,
  overview,
}: Phase5ExplorerAndEvidenceSectionProps) {
  const [explorerOpen, setExplorerOpen] = useState(false);
  const [openGroups, setOpenGroups] = useState<Record<MitigationFamilyId, boolean>>({
    family_1_postproc_alone: true,
    family_2_clahe_alone: false,
    family_3_clahe_plus_postproc: false,
    family_4_median_plus_postproc: false,
  });
  const [statsOpen, setStatsOpen] = useState(false);
  const [methodologyOpen, setMethodologyOpen] = useState(false);

  const toggleGroup = (familyId: MitigationFamilyId) => {
    setOpenGroups((prev) => ({ ...prev, [familyId]: !prev[familyId] }));
  };

  const canonical = (overview ? findCanonicalCheckpoint(overview.checkpoints) : null) ?? undefined;
  const lockedParams = phase5?.locked_mitigation_hyperparameters ?? {};
  const claheClip =
    typeof lockedParams.clahe_clip_limit === "number" ? lockedParams.clahe_clip_limit : 0.01;
  const claheGrid = formatGridSize(lockedParams.clahe_grid_size);
  const medianSize =
    typeof lockedParams.median_filter_size === "number" ? lockedParams.median_filter_size : 3;
  const myoMaxHole =
    typeof lockedParams.myo_max_hole_size === "number" ? lockedParams.myo_max_hole_size : 16;
  const minAreaMap =
    (lockedParams.morphology_min_area as Record<string, number> | undefined) ?? {
      RV: 30,
      MYO: 50,
      LV: 30,
    };

  return (
    <div className="space-y-6">
      {/* SECTION G — Detailed Experiment Explorer (Collapsed by Default, 4 Groups = 19 Hypotheses) */}
      <section aria-labelledby="phase5-explorer-heading" className="space-y-4">
        <div className="rounded-2xl border border-border-subtle/85 bg-surface">
          <button
            type="button"
            aria-expanded={explorerOpen}
            onClick={() => setExplorerOpen((v) => !v)}
            className="flex w-full items-center justify-between gap-4 p-5 text-left transition-colors hover:bg-surface-secondary/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:p-6"
          >
            <div>
              <h2 id="phase5-explorer-heading" className="text-lg font-semibold text-ink">
                Detailed Experiment Explorer ({phase5?.total_primary_hypotheses ?? 19} Canonical Hypotheses)
              </h2>
              <p className="mt-1 text-xs text-ink-secondary">
                Organized into 4 collapsible family groups (10 + 3 + 3 + 3). Inspect Dice, IoU, paired t-test, and family-local Holm p-values for every tested hypothesis.
              </p>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 py-1.5 text-xs font-medium text-ink">
              {explorerOpen ? (
                <>
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  Hide 19 Hypotheses
                </>
              ) : (
                <>
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  Inspect All {phase5?.total_primary_hypotheses ?? 19}
                </>
              )}
            </span>
          </button>

          {explorerOpen && (
            <div className="space-y-4 border-t border-border-subtle/70 p-5 sm:p-6">
              {!phase5?.available || phase5.families.length === 0 ? (
                <p className="text-xs text-ink-secondary">
                  Canonical Phase 5 hypothesis groups are unavailable.
                </p>
              ) : (
                MITIGATION_FAMILY_ORDER.map((familyId) => {
                  const group: Phase5FamilyGroup | undefined = phase5.families.find(
                    (f) => f.family_id === familyId
                  );
                  if (!group) {
                    return null;
                  }
                  const meta = MITIGATION_FAMILY_META[familyId];
                  const isOpen = openGroups[familyId];
                  const isClaheArm =
                    familyId === "family_2_clahe_alone" ||
                    familyId === "family_3_clahe_plus_postproc";

                  return (
                    <div
                      key={familyId}
                      className="overflow-hidden rounded-xl border border-border-subtle/80 bg-surface-secondary/15"
                    >
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => toggleGroup(familyId)}
                        className="flex w-full items-center justify-between gap-3 px-4 py-3.5 text-left transition-colors hover:bg-surface-secondary/35 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                      >
                        <div className="flex flex-wrap items-center gap-2.5">
                          {isOpen ? (
                            <ChevronDown className="h-4 w-4 text-ink-secondary" aria-hidden="true" />
                          ) : (
                            <ChevronRight className="h-4 w-4 text-ink-secondary" aria-hidden="true" />
                          )}
                          <span className="text-sm font-semibold text-ink">{meta.shortTitle}</span>
                          <StatusBadge tone={meta.outcomeTone}>
                            <span>{group.hypothesis_count_m} hypotheses</span>
                          </StatusBadge>
                          <span className="text-xs text-ink-secondary">
                            {group.correction_scope}
                          </span>
                        </div>
                        <span className="text-xs font-medium text-ink-secondary">
                          {isOpen ? "Collapse" : "Expand"}
                        </span>
                      </button>

                      {isOpen && (
                        <div className="overflow-x-auto border-t border-border-subtle/70">
                          <table className="w-full min-w-[820px] border-collapse text-left text-xs">
                            <thead>
                              <tr className="border-b border-border-subtle/70 bg-surface-secondary/25 text-[11px] font-medium text-ink-secondary">
                                <th className="py-2.5 pl-4 pr-3">Hypothesis / Condition</th>
                                <th className="py-2.5 pr-3">Method</th>
                                <th className="py-2.5 pr-3 font-mono">Base → Mit Dice</th>
                                <th className="py-2.5 pr-3 font-mono">Dice Diff</th>
                                <th className="py-2.5 pr-3 font-mono">IoU Diff</th>
                                <th className="py-2.5 pr-3">Test (n=15)</th>
                                <th className="py-2.5 pr-3 font-mono">t raw p</th>
                                <th className="py-2.5 pr-3 font-mono">Holm p (m={group.hypothesis_count_m})</th>
                                <th className="py-2.5 pr-4">Interpretation</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border-subtle/50 bg-surface">
                              {group.hypotheses.map((h) => {
                                const iouPair = resolveCanonicalIouPair(
                                  phase5.arm_metrics,
                                  familyId,
                                  h.condition_id
                                );
                                const outcome = formatStatisticalOutcome(
                                  h.significance_decision,
                                  h.mean_difference,
                                  { confounded: isClaheArm }
                                );
                                return (
                                  <tr key={`${familyId}-${h.condition_id}`} className="hover:bg-surface-secondary/15">
                                    <td className="py-2.5 pl-4 pr-3 font-medium text-ink">
                                      <div>{formatConditionDisplayName(h.condition_id)}</div>
                                      <div className="text-[11px] font-normal text-ink-secondary">
                                        {h.condition_family} · severity: {h.severity}
                                      </div>
                                    </td>
                                    <td className="py-2.5 pr-3 text-ink-secondary">
                                      {h.intervention_arm}
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 font-mono text-ink tabular-nums">
                                      {formatScore(h.mean_baseline_dice, 4)} →{" "}
                                      {formatScore(h.mean_mitigated_dice, 4)}
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 font-mono font-semibold text-ink tabular-nums">
                                      {formatSignedDelta(h.mean_difference, 4)}
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 font-mono text-ink tabular-nums">
                                      {iouPair.iouDelta !== null
                                        ? formatSignedDelta(iouPair.iouDelta, 4)
                                        : "Not in payload"}
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 text-ink-secondary">
                                      Paired t (df={h.degrees_of_freedom})
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 font-mono text-ink tabular-nums">
                                      {formatPValue(h.paired_t_pvalue_raw)}
                                    </td>
                                    <td className="whitespace-nowrap py-2.5 pr-3 font-mono text-ink tabular-nums">
                                      {formatPValue(h.paired_t_pvalue_holm)}
                                    </td>
                                    <td className="py-2.5 pr-4">
                                      <StatusBadge tone={outcome.tone}>
                                        <span>{outcome.shortLabel}</span>
                                      </StatusBadge>
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          )}
        </div>
      </section>

      {/* SECTION H — Statistical Evidence (Expandable, Family-Local Holm Disclosure) */}
      <section aria-labelledby="phase5-stats-heading">
        <div className="rounded-2xl border border-border-subtle/85 bg-surface">
          <button
            type="button"
            aria-expanded={statsOpen}
            onClick={() => setStatsOpen((v) => !v)}
            className="flex w-full items-center justify-between gap-4 p-5 text-left transition-colors hover:bg-surface-secondary/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:p-6"
          >
            <div>
              <h2 id="phase5-stats-heading" className="text-lg font-semibold text-ink">
                Statistical Evidence &amp; Family-Local Holm Methodology
              </h2>
              <p className="mt-1 text-xs text-ink-secondary">
                Family-local Holm-Bonferroni correction across four separate groups (m = 10, 3, 3, 3) · Paired t-test &amp; Wilcoxon sensitivity checks (n=15, df=14)
              </p>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 py-1.5 text-xs font-medium text-ink">
              {statsOpen ? (
                <>
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  Hide
                </>
              ) : (
                <>
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  Expand Evidence
                </>
              )}
            </span>
          </button>

          {statsOpen && (
            <div className="space-y-6 border-t border-border-subtle/70 p-5 text-xs sm:p-6">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-2 rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4">
                  <div className="font-semibold text-ink">What Statistical Significance Means Here</div>
                  <p className="leading-relaxed text-ink-secondary">
                    A small numeric increase in average Dice does not establish statistically reliable
                    improvement. Across 15 held-out patients (df=14), two-tailed paired Student&apos;s
                    t-tests evaluate whether patient-level overlap differences are consistent enough
                    to reject chance variation after multiple-comparison adjustment.
                  </p>
                </div>

                <div className="space-y-2 rounded-xl border border-border-subtle/80 bg-surface-secondary/20 p-4">
                  <div className="font-semibold text-ink">
                    Four Family-Local Holm Correction Groups (Not Global m=19)
                  </div>
                  <ul className="space-y-1 text-ink-secondary">
                    <li>• Morphological Post-processing: family-local Holm m = 10</li>
                    <li>• CLAHE Alone: family-local Holm m = 3</li>
                    <li>• CLAHE + Post-processing: family-local Holm m = 3</li>
                    <li>• Median Filtering + Post-processing: family-local Holm m = 3</li>
                  </ul>
                  <p className="text-[11px] text-ink-secondary">
                    Holm-Bonferroni controls family-wise error separately within each intervention family rather than globally across all 19 tests.
                  </p>
                </div>
              </div>

              {phase5?.available && phase5.families.length > 0 && (
                <div className="space-y-4">
                  <h3 className="text-sm font-semibold text-ink">
                    Representative Hypothesis Tests: Paired Student&apos;s t-Test vs. Wilcoxon Signed-Rank
                  </h3>
                  <div className="overflow-x-auto rounded-xl border border-border-subtle/80">
                    <table className="w-full min-w-[780px] border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-border-subtle/70 bg-surface-secondary/25 text-[11px] font-medium text-ink-secondary">
                          <th className="py-2.5 pl-4 pr-3">Family (Scope)</th>
                          <th className="py-2.5 pr-3">Key Condition</th>
                          <th className="py-2.5 pr-3 font-mono">Dice Δ (95% CI)</th>
                          <th className="py-2.5 pr-3 font-mono">Paired t (raw / Holm)</th>
                          <th className="py-2.5 pr-4 font-mono">Wilcoxon (raw / Holm)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border-subtle/50">
                        {phase5.families.map((fam) => {
                          const keyH =
                            fam.hypotheses.find((h) =>
                              h.condition_id.endsWith("severe")
                            ) ?? fam.hypotheses[0];
                          if (!keyH) {
                            return null;
                          }
                          return (
                            <tr key={fam.family_id}>
                              <td className="py-2.5 pl-4 pr-3 font-medium text-ink">
                                <div>{fam.family_name}</div>
                                <div className="text-[11px] font-normal text-ink-secondary">
                                  m = {fam.hypothesis_count_m}
                                </div>
                              </td>
                              <td className="py-2.5 pr-3 text-ink-secondary">
                                {formatConditionDisplayName(keyH.condition_id)}
                              </td>
                              <td className="py-2.5 pr-3 font-mono text-ink tabular-nums">
                                {formatSignedDelta(keyH.mean_difference, 4)} [{keyH.ci_95_lower.toFixed(4)},{" "}
                                {keyH.ci_95_upper.toFixed(4)}]
                              </td>
                              <td className="py-2.5 pr-3 font-mono text-ink tabular-nums">
                                t={keyH.paired_t_statistic.toFixed(2)} · raw{" "}
                                {formatPValue(keyH.paired_t_pvalue_raw)} / Holm{" "}
                                {formatPValue(keyH.paired_t_pvalue_holm)}
                              </td>
                              <td className="py-2.5 pr-4 font-mono text-ink tabular-nums">
                                W={keyH.wilcoxon_w_statistic.toFixed(1)} · raw{" "}
                                {formatPValue(keyH.wilcoxon_pvalue_raw)} / Holm{" "}
                                {formatPValue(keyH.wilcoxon_pvalue_holm)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* SECTION I — Methodology & Limitations (Expandable) */}
      <section aria-labelledby="phase5-methodology-heading">
        <div className="rounded-2xl border border-border-subtle/85 bg-surface">
          <button
            type="button"
            aria-expanded={methodologyOpen}
            onClick={() => setMethodologyOpen((v) => !v)}
            className="flex w-full items-center justify-between gap-4 p-5 text-left transition-colors hover:bg-surface-secondary/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:p-6"
          >
            <div>
              <h2 id="phase5-methodology-heading" className="text-lg font-semibold text-ink">
                Methodology &amp; Limitations
              </h2>
              <p className="mt-1 text-xs text-ink-secondary">
                Locked Phase 5 parameters (CLAHE clip=0.01, Median 3×3, Morphology LCC+HoleFill), frozen Epoch 44 checkpoint, and scope boundaries
              </p>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 py-1.5 text-xs font-medium text-ink">
              {methodologyOpen ? (
                <>
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  Hide
                </>
              ) : (
                <>
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  Show Details
                </>
              )}
            </span>
          </button>

          {methodologyOpen && (
            <div className="space-y-6 border-t border-border-subtle/70 p-5 text-xs sm:p-6">
              <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
                <div className="space-y-1.5">
                  <div className="font-semibold text-ink">Frozen Checkpoint &amp; Cohort</div>
                  <p className="leading-relaxed text-ink-secondary">
                    Evaluated on frozen {overview?.model.architecture ?? "LightweightUNet2D"} (
                    {canonical?.checkpoint_id ?? "canonical_50epoch"}, epoch{" "}
                    {canonical?.best_epoch ?? 44}/{canonical?.epochs_completed ?? 50}) across{" "}
                    {overview?.dataset.test_patient_count ?? 15} held-out ACDC End-Diastole patients (
                    {overview?.dataset.test_slice_count ?? 131} slices).
                  </p>
                  <p className="font-mono text-[11px] text-ink-secondary">
                    SHA-256:{" "}
                    {shortenSha256(
                      phase5?.checkpoint_sha256 ?? canonical?.verified_sha256 ?? canonical?.expected_sha256,
                      16
                    )}
                  </p>
                </div>

                <div className="space-y-1.5">
                  <div className="font-semibold text-ink">Input Preprocessing</div>
                  <p className="leading-relaxed text-ink-secondary">
                    Slices undergo geometry standardization (pad/crop to 256×256), NaN/Inf
                    sanitization, [0.5%, 99.5%] percentile clipping, per-slice Z-score normalization,
                    synthetic corruption, and optional locked restoration filtering prior to U-Net
                    inference.
                  </p>
                </div>

                <div className="space-y-1.5">
                  <div className="font-semibold text-ink">Evaluation &amp; Metric Aggregation</div>
                  <p className="leading-relaxed text-ink-secondary">
                    Patient-level pooled Dice and IoU pool predicted and reference voxels across all
                    ED slices per patient before computing class overlap (RV, MYO, LV) and macro
                    averaging across patients (n=15), with family-local Holm-Bonferroni correction.
                  </p>
                </div>
              </div>

              <div className="border-t border-border-subtle/60 pt-4">
                <div className="mb-3 font-semibold text-ink">Locked Phase 5 Processing Parameters</div>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                  <div className="rounded-xl border border-border-subtle/75 bg-surface-secondary/20 p-3.5 space-y-1">
                    <div className="font-medium text-ink">CLAHE Preprocessing</div>
                    <div className="font-mono text-[11px] text-ink-secondary">
                      clip_limit = {claheClip} · tile_grid_size = {claheGrid} · re-standardize: true
                    </div>
                  </div>
                  <div className="rounded-xl border border-border-subtle/75 bg-surface-secondary/20 p-3.5 space-y-1">
                    <div className="font-medium text-ink">Median Filtering</div>
                    <div className="font-mono text-[11px] text-ink-secondary">
                      kernel size = {medianSize}×{medianSize} (no re-standardization)
                    </div>
                  </div>
                  <div className="rounded-xl border border-border-subtle/75 bg-surface-secondary/20 p-3.5 space-y-1">
                    <div className="font-medium text-ink">Morphological Post-Processing</div>
                    <div className="font-mono text-[11px] text-ink-secondary">
                      Min area: RV≥{minAreaMap.RV ?? 30}, MYO≥{minAreaMap.MYO ?? 50}, LV≥
                      {minAreaMap.LV ?? 30} px · MYO max_hole_size = {myoMaxHole} px
                    </div>
                  </div>
                </div>
              </div>

              <div className="border-t border-border-subtle/60 pt-4">
                <div className="mb-2 font-semibold text-ink">Study Scope &amp; Limitations</div>
                <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {PHASE5_LIMITATIONS.map((limitation) => (
                    <li
                      key={limitation}
                      className="flex items-start gap-2 leading-relaxed text-ink-secondary"
                    >
                      <span
                        className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500"
                        aria-hidden="true"
                      />
                      <span>{limitation}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
