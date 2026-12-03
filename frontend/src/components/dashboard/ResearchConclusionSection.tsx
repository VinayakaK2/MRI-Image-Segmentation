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

/** Section 7: Final Research Conclusion, Explicit Limitations, and Secondary Workspace Links. */
export function ResearchConclusionSection() {
  return (
    <section
      id="conclusion-limitations"
      aria-labelledby="conclusion-heading"
      className="scroll-mt-20 space-y-4"
    >
      <div>
        <h2 id="conclusion-heading" className="text-[18px] font-semibold text-ink">
          Final Research Conclusion &amp; Limitations
        </h2>
        <p className="mt-0.5 text-xs text-ink-secondary">
          Clear distinction between empirically supported findings and unverified clinical or methodological claims
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* What the Study Established */}
        <article className="rounded-card border border-border-subtle bg-surface p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold text-ink">
              <CheckCircle2 className="h-4 w-4 text-status-success" aria-hidden="true" />
              <span>What This Study Established</span>
            </h3>
            <StatusBadge tone="success">Evidence-Backed</StatusBadge>
          </div>

          <ul className="space-y-2 text-xs leading-relaxed text-ink-secondary">
            {ESTABLISHED_FINDINGS.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-status-success" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </article>

        {/* What the Study Did NOT Establish */}
        <article className="rounded-card border border-border-subtle bg-surface p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold text-ink">
              <ShieldOff className="h-4 w-4 text-status-warning" aria-hidden="true" />
              <span>What This Study Did NOT Establish (Limitations)</span>
            </h3>
            <StatusBadge tone="warning">Scope Boundaries</StatusBadge>
          </div>

          <ul className="space-y-2 text-xs leading-relaxed text-ink-secondary">
            {NOT_ESTABLISHED.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-status-warning" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </article>
      </div>

      {/* Compact Secondary Workspace Link */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-card border border-border-subtle bg-surface px-4 py-3 text-xs">
        <div className="flex items-center gap-2.5 text-ink-secondary">
          <Activity className="h-4 w-4 text-accent" aria-hidden="true" />
          <span>
            Want to examine individual ACDC slices, preprocessing intermediates, and live blur/contrast contours side-by-side?
          </span>
        </div>
        <Link
          to="/segmentation"
          className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 font-semibold text-white transition-colors hover:bg-accent-hover dark:text-slate-950"
        >
          <span>Open Segmentation Workspace</span>
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </Link>
      </div>
    </section>
  );
}
