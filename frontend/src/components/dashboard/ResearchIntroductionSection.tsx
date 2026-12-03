import { useState } from "react";
import { ChevronDown, ChevronRight, FlaskConical } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { ProjectModelSummary } from "@/components/dashboard/ProjectModelSummary";
import type { OverviewResponse } from "@/types/api";

interface ResearchIntroductionSectionProps {
  overview: OverviewResponse;
}

const WORKFLOW_STEPS = [
  {
    step: "1. Clean Reference",
    detail: "Evaluate canonical LightweightUNet2D contours on unperturbed ACDC End-Diastole test scans (15 patients, 131 slices).",
  },
  {
    step: "2. Controlled Stress",
    detail: "Apply parameterized Gaussian noise, isotropic Gaussian blur, and linear contrast reduction across nine synthetic conditions.",
  },
  {
    step: "3. Recovery Interventions",
    detail: "Test morphological cleanup, CLAHE contrast enhancement, and median filtering across four treatment groups to see if lost contours recover.",
  },
  {
    step: "4. Normalization & Statistical Audit",
    detail: "Control for multiple comparisons within each intervention family and verify whether CLAHE gains came from intensity normalization rather than contrast enhancement.",
  },
];

/** Section 1: Doctor-first Research Introduction, Scope, Workflow, and Level-3 Technical Details. */
export function ResearchIntroductionSection({ overview }: ResearchIntroductionSectionProps) {
  const [showTechnicalDetails, setShowTechnicalDetails] = useState(false);

  return (
    <section
      id="research-introduction"
      aria-labelledby="research-intro-heading"
      className="scroll-mt-20 space-y-4 rounded-card border border-border-subtle bg-surface p-5"
    >
      {/* Level 1: Doctor-facing research problem and objective */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="max-w-4xl space-y-2">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-accent">
            <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Research Context &amp; Objective</span>
          </div>
          <h2 id="research-intro-heading" className="text-[19px] font-semibold leading-snug text-ink">
            {overview.project_title}
          </h2>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Automated cardiac MRI segmentation delineates the <strong className="text-ink">right ventricle (RV)</strong>,{" "}
            <strong className="text-ink">myocardium (MYO)</strong>, and{" "}
            <strong className="text-ink">left ventricle (LV)</strong> from short-axis cine images. This study characterizes how controlled, synthetic degradations in image quality—<strong className="text-ink">Gaussian noise</strong>,{" "}
            <strong className="text-ink">Gaussian blur</strong>, and <strong className="text-ink">contrast reduction</strong>—affect boundary reproduction by a lightweight 2D U-Net (<span className="font-mono text-xs">{overview.model.architecture}</span>), and tests whether classical preprocessing (CLAHE, median filtering) and morphological post-processing can reliably recover lost anatomy.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap gap-2">
          <StatusBadge tone="neutral">
            {overview.dataset.test_patient_count} ACDC Test Patients · {overview.dataset.test_slice_count} {overview.dataset.evaluated_phase} Slices
          </StatusBadge>
        </div>
      </div>

      {/* Compact Experimental Workflow Strip */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {WORKFLOW_STEPS.map((item) => (
          <div
            key={item.step}
            className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-3"
          >
            <div className="text-xs font-semibold text-ink">{item.step}</div>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">{item.detail}</p>
          </div>
        ))}
      </div>

      {/* Clinical Boundary & Level-3 Expandable Model Specification */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border-subtle pt-3 text-xs">
        <p className="text-ink-secondary">
          <strong className="text-ink">Scope note:</strong> This controlled research evaluation uses synthetic perturbations on held-out End-Diastole ACDC scans; it does not establish clinical diagnostic reliability or general robustness across real MRI scanners.
        </p>

        <button
          type="button"
          onClick={() => setShowTechnicalDetails((prev) => !prev)}
          aria-expanded={showTechnicalDetails}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-border-subtle bg-surface-secondary/60 px-3 py-1.5 text-xs font-medium text-ink hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {showTechnicalDetails ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span>Technical Model, Checkpoint &amp; Cohort Details</span>
        </button>
      </div>

      {showTechnicalDetails && (
        <div className="pt-1">
          <ProjectModelSummary overview={overview} />
        </div>
      )}
    </section>
  );
}
