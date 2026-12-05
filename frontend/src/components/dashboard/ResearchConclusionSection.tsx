import { Activity, ArrowRight, CheckCircle2, ShieldOff } from "lucide-react";
import { Link } from "react-router-dom";
import { StatusBadge } from "@/components/common/StatusBadge";

const ESTABLISHED_FINDINGS = [
  "Evaluated 4-class cardiac MRI segmentation (Background, RV, MYO, LV) with LightweightUNet2D (1.96M parameters, 2D slice architecture) on ACDC End-Diastole test scans (patient-level pooled n=15, baseline Dice 0.8958; slice-level n=131 ED slices: 130 with ≥1 annotated foreground pixel and 1 background-only).",
  "The model remained comparatively stable under tested Gaussian noise conditions (0.8958 → 0.8913 Dice; differences did not remain significant after Holm adjustment across m=9 stress conditions).",
  "Moderate (σ=1.50 px, 0.8540 Dice) and severe (σ=2.50 px, 0.7775 Dice, -13.15%, Holm p=4.11e-4) Gaussian blur significantly degraded segmentation, with severe blur producing the largest observed loss.",
  "Severe contrast reduction (α=0.25) significantly degraded segmentation (0.8958 → 0.8158 Dice, -8.85%, Holm p=3.55e-3), whereas mild and moderate contrast reduction did not.",
  "Tested morphological post-processing (0/10 Holm-significant) and 3×3 median filtering (0/3 improved) did not establish statistically reliable recovery.",
  "Apparent CLAHE contrast recovery (+0.0738 Dice) was explained by intensity normalization invariance: Z-score normalization alone recovered +0.0800 Dice, and CLAHE introduced a net -0.0062 Dice penalty relative to normalization alone.",
];

const NOT_ESTABLISHED = [
  "General robustness to real-world clinical MRI acquisition variability (scanner vendors, coil inhomogeneity, respiratory motion, or 3D multi-phase cardiac motion).",
  "Clinical diagnostic accuracy, volumetric ejection-fraction reliability, or readiness for unsupervised clinical decision-making.",
  "Universal effectiveness of classical preprocessing (CLAHE, median filtering) or morphological post-processing for restoring degraded cardiac MRI scans.",
  "An independent segmentation benefit from CLAHE contrast enhancement.",
  "Generalization beyond the held-out ACDC End-Diastole test cohort (n=15), single 2D U-Net architecture, and three tested synthetic perturbation families.",
];

/** Section 7: Open Editorial Final Research Conclusion, Explicit Limitations, and Workspace Link. */
export function ResearchConclusionSection() {
  return (
    <section
      id="conclusion-limitations"
      aria-labelledby="conclusion-heading"
      className="scroll-mt-28 space-y-10 border-t border-border-subtle/80 pt-12 sm:pt-14"
    >
      <div className="max-w-3xl space-y-1.5">
        <h2 id="conclusion-heading" className="text-xl font-semibold tracking-tight text-ink sm:text-[22px]">
          Final Research Conclusion &amp; Limitations
        </h2>
        <p className="text-sm text-ink-secondary">
          Clear distinction between empirically supported findings and unverified clinical or methodological claims
        </p>
      </div>

      <div className="grid grid-cols-1 gap-10 lg:grid-cols-2 lg:gap-12">
        {/* What the Study Established */}
        <article className="space-y-5 border-t border-border-subtle pt-6">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-[17px] font-semibold text-ink">
              <CheckCircle2 className="h-4 w-4 text-status-success" aria-hidden="true" />
              <span>What This Study Established</span>
            </h3>
            <StatusBadge tone="success">Evidence-Backed</StatusBadge>
          </div>

          <ul className="space-y-3.5 text-[13.5px] leading-[1.7] text-ink-secondary">
            {ESTABLISHED_FINDINGS.map((item) => (
              <li key={item} className="flex items-start gap-3">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-status-success" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </article>

        {/* What the Study Did NOT Establish */}
        <article className="space-y-5 border-t border-border-subtle pt-6">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-[17px] font-semibold text-ink">
              <ShieldOff className="h-4 w-4 text-status-warning" aria-hidden="true" />
              <span>What This Study Did NOT Establish (Limitations)</span>
            </h3>
            <StatusBadge tone="warning">Scope Boundaries</StatusBadge>
          </div>

          <ul className="space-y-3.5 text-[13.5px] leading-[1.7] text-ink-secondary">
            {NOT_ESTABLISHED.map((item) => (
              <li key={item} className="flex items-start gap-3">
                <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-status-warning" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </article>
      </div>

      {/* Quiet Editorial Workspace Footer */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border-subtle/75 pt-6 text-sm">
        <div className="flex items-center gap-2.5 text-ink-secondary">
          <Activity className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          <span>
            Examine individual ACDC slices, preprocessing intermediates, and live contours interactively.
          </span>
        </div>
        <Link
          to="/segmentation"
          className="inline-flex items-center gap-2 rounded-full bg-accent px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-accent-hover dark:text-slate-950"
        >
          <span>Open Segmentation Workspace</span>
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </Link>
      </div>
    </section>
  );
}
