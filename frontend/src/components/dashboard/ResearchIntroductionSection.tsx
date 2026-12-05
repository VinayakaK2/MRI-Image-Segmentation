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

/** Section 1: Open editorial Research Introduction, Scope, Workflow, and Level-3 Technical Details. */
export function ResearchIntroductionSection({ overview }: ResearchIntroductionSectionProps) {
  const [showTechnicalDetails, setShowTechnicalDetails] = useState(false);

  return (
    <section
      id="research-introduction"
      aria-labelledby="research-intro-heading"
      className="scroll-mt-28 space-y-8"
    >
      {/* Level 1: Open Editorial Objective */}
      <div className="flex flex-col gap-5 lg:flex-row lg:items-start lg:justify-between">
        <div className="max-w-3xl space-y-3.5">
          <div className="inline-flex items-center gap-2 text-xs font-medium tracking-wide text-accent">
            <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Research Context &amp; Objective</span>
          </div>
          <h2
            id="research-intro-heading"
            className="text-xl font-semibold leading-snug tracking-tight text-ink sm:text-2xl"
          >
            {overview.project_title}
          </h2>
          <p className="max-w-[66ch] text-[15px] leading-[1.75] text-ink-secondary">
            Automated cardiac MRI segmentation traces the <span className="font-medium text-ink">right ventricle (RV)</span>,{" "}
            <span className="font-medium text-ink">myocardium (MYO)</span>, and{" "}
            <span className="font-medium text-ink">left ventricle (LV)</span> on short-axis cine images. This study evaluates how controlled degradations in image quality—Gaussian noise, Gaussian blur, and contrast reduction—affect a lightweight 2D U-Net (<span className="font-mono text-[13px] text-ink">{overview.model.architecture}</span>), and examines whether tested image preprocessing and post-processing can reliably recover lost contours.
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap gap-2 pt-1">
          <StatusBadge tone="neutral">
            {overview.dataset.test_patient_count} ACDC Test Patients · {overview.dataset.test_slice_count} {overview.dataset.evaluated_phase} Slices
          </StatusBadge>
        </div>
      </div>

      {/* Unboxed Experimental Workflow Strip (hairline top rules instead of cards) */}
      <div className="grid grid-cols-1 gap-x-8 gap-y-6 pt-2 sm:grid-cols-2 lg:grid-cols-4">
        {WORKFLOW_STEPS.map((item) => (
          <div
            key={item.step}
            className="border-t border-border-subtle pt-4"
          >
            <div className="text-sm font-medium text-ink">{item.step}</div>
            <p className="mt-2 text-[13px] leading-relaxed text-ink-secondary">{item.detail}</p>
          </div>
        ))}
      </div>

      {/* Scope Boundary & Subtle Expandable Technical Specification */}
      <div className="flex flex-col gap-4 border-t border-border-subtle/70 pt-5 sm:flex-row sm:items-center sm:justify-between">
        <p className="max-w-2xl text-xs leading-relaxed text-ink-secondary">
          <span className="font-medium text-ink">Scope note:</span> This controlled evaluation applies synthetic perturbations to held-out End-Diastole ACDC scans; it does not establish clinical diagnostic reliability or general robustness across hospital MRI scanners.
        </p>

        <button
          type="button"
          onClick={() => setShowTechnicalDetails((prev) => !prev)}
          aria-expanded={showTechnicalDetails}
          className="inline-flex shrink-0 items-center gap-1.5 self-start text-xs font-medium text-accent transition-colors hover:text-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:self-center"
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
