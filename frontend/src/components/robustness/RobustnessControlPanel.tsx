import { useState } from "react";
import { AlertCircle, ChevronDown, ChevronRight } from "lucide-react";
import { StudySelectionPanel } from "@/components/segmentation/StudySelectionPanel";
import type {
  RobustnessFamilyId,
  RobustnessSeverityId,
} from "@/hooks/use-robustness-comparison";
import type {
  Phase4ConditionRecord,
  Phase4Payload,
  SelectedSlicePreview,
  SliceMetadataItem,
  TestPatientItem,
} from "@/types/api";

export interface CorruptionFamilyDefinition {
  id: RobustnessFamilyId;
  name: string;
  description: string;
}

export const CORRUPTION_FAMILY_DEFINITIONS: CorruptionFamilyDefinition[] = [
  {
    id: "gaussian_noise",
    name: "Gaussian Noise",
    description: "Introduces random intensity variations into the MRI image.",
  },
  {
    id: "gaussian_blur",
    name: "Gaussian Blur",
    description: "Reduces fine image details and softens anatomical boundaries.",
  },
  {
    id: "contrast_reduction",
    name: "Contrast Reduction",
    description: "Reduces intensity differences between surrounding tissues.",
  },
];

const SEVERITY_TIERS: Array<{ id: RobustnessSeverityId; label: string }> = [
  { id: "mild", label: "Mild" },
  { id: "moderate", label: "Moderate" },
  { id: "severe", label: "Severe" },
];

interface RobustnessControlPanelProps {
  selectedFamily: RobustnessFamilyId;
  onSelectFamily: (family: RobustnessFamilyId) => void;
  selectedSeverity: RobustnessSeverityId;
  onSelectSeverity: (severity: RobustnessSeverityId) => void;
  phase4: Phase4Payload | null | undefined;
  selectedCondition: Phase4ConditionRecord | null;
  patients: TestPatientItem[];
  isLoadingPatients: boolean;
  patientsError: unknown;
  onRetryPatients: () => void;
  selectedPatientId: string | null;
  selectedSliceIndex: number | null;
  selectedPatient: TestPatientItem | null;
  selectedSliceMeta: SliceMetadataItem | null;
  slicePreview: SelectedSlicePreview | null;
  isLoadingPreview: boolean;
  previewError: unknown;
  onRetryPreview: () => void;
  onSelectPatient: (patientId: string) => void;
  onSelectSlice: (sliceIndex: number) => void;
}

/** Sections B, C, and D: Corruption family cards, severity selector, and dataset-backed patient/slice selector. */
export function RobustnessControlPanel({
  selectedFamily,
  onSelectFamily,
  selectedSeverity,
  onSelectSeverity,
  phase4,
  selectedCondition,
  patients,
  isLoadingPatients,
  patientsError,
  onRetryPatients,
  selectedPatientId,
  selectedSliceIndex,
  selectedPatient,
  selectedSliceMeta,
  slicePreview,
  isLoadingPreview,
  previewError,
  onRetryPreview,
  onSelectPatient,
  onSelectSlice,
}: RobustnessControlPanelProps) {
  const [showTechnicalParams, setShowTechnicalParams] = useState(false);

  const familyConditions =
    phase4?.available
      ? phase4.conditions.filter((c) => c.family === selectedFamily)
      : [];
  const activeFamilyMeta = CORRUPTION_FAMILY_DEFINITIONS.find((f) => f.id === selectedFamily);

  const isPhase4Loaded = Boolean(phase4?.available);

  return (
    <div className="space-y-8">
      {/* SECTION B — Corruption Family Selector */}
      <section aria-labelledby="corruption-family-heading" className="space-y-4">
        <div className="space-y-1">
          <h2 id="corruption-family-heading" className="text-lg font-semibold text-ink">
            Image-Quality Variation
          </h2>
          <p className="text-sm text-ink-secondary">
            Select a controlled MRI degradation family to inspect its visual and quantitative effect on cardiac contours.
          </p>
        </div>

        <div
          className="grid grid-cols-1 gap-4 md:grid-cols-3"
          role="radiogroup"
          aria-label="Corruption family selector"
        >
          {CORRUPTION_FAMILY_DEFINITIONS.map((family) => {
            const active = selectedFamily === family.id;
            return (
              <button
                key={family.id}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => onSelectFamily(family.id)}
                className={`flex flex-col justify-between rounded-2xl border p-5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  active
                    ? "border-accent bg-accent-subtle/35"
                    : "border-border-subtle/85 bg-surface hover:border-accent/60"
                }`}
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-base font-semibold text-ink">{family.name}</span>
                    <span
                      className={`h-2.5 w-2.5 rounded-full border ${
                        active
                          ? "border-accent bg-accent"
                          : "border-border-subtle bg-transparent"
                      }`}
                      aria-hidden="true"
                    />
                  </div>
                  <p className="text-sm leading-relaxed text-ink-secondary">
                    {family.description}
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* SECTION C & D — Severity & Study Selection */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Section C: Severity Selector */}
        <section
          aria-labelledby="severity-selector-heading"
          className="flex flex-col justify-between space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-6 lg:col-span-5"
        >
          <div className="space-y-4">
            <div className="space-y-1">
              <h2 id="severity-selector-heading" className="text-base font-semibold text-ink">
                Degradation Severity
              </h2>
              <p className="text-xs leading-relaxed text-ink-secondary">
                {activeFamilyMeta?.name}: {activeFamilyMeta?.description}
              </p>
            </div>

            <div className="grid grid-cols-3 gap-2" role="group" aria-label="Severity selector">
              {SEVERITY_TIERS.map((tier) => {
                const matched = familyConditions.find((c) => c.severity === tier.id);
                const unavailable = isPhase4Loaded && !matched;
                const active = selectedSeverity === tier.id;

                return (
                  <button
                    key={tier.id}
                    type="button"
                    aria-pressed={active}
                    disabled={unavailable}
                    onClick={() => onSelectSeverity(tier.id)}
                    className={`rounded-xl border px-3 py-2.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                      active
                        ? "border-accent bg-accent-subtle text-accent"
                        : "border-border-subtle bg-surface-secondary/35 text-ink hover:border-accent/60"
                    } disabled:cursor-not-allowed disabled:opacity-45`}
                  >
                    {tier.label}
                  </button>
                );
              })}
            </div>

            {isPhase4Loaded && !selectedCondition && (
              <div
                role="status"
                className="flex items-start gap-2 rounded-xl bg-[var(--status-warning-bg)] p-3 text-xs text-status-warning"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>
                  Canonical configuration for{" "}
                  <span className="font-medium capitalize">
                    {activeFamilyMeta?.name} ({selectedSeverity})
                  </span>{" "}
                  is unavailable in the current backend Phase 4 artifacts.
                </span>
              </div>
            )}
          </div>

          {/* Expandable Technical Parameters (kept out of primary selector UI) */}
          <div className="border-t border-border-subtle/60 pt-3">
            <button
              type="button"
              onClick={() => setShowTechnicalParams((prev) => !prev)}
              aria-expanded={showTechnicalParams}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-ink-secondary transition-colors hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              {showTechnicalParams ? (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>Technical Condition Parameters</span>
            </button>

            {showTechnicalParams && (
              <div className="mt-3 space-y-2 rounded-xl bg-surface-secondary/35 p-3.5 text-xs text-ink-secondary">
                {familyConditions.length > 0 ? (
                  <>
                    <div className="font-medium text-ink">
                      Registered Phase 4 parameters ({activeFamilyMeta?.name})
                    </div>
                    <ul className="space-y-1 font-mono text-[11px]">
                      {familyConditions.map((cond) => (
                        <li key={cond.condition_id} className="flex justify-between gap-2">
                          <span className="capitalize text-ink">{cond.severity}:</span>
                          <span>
                            {cond.param_value} {cond.units}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : selectedFamily === "contrast_reduction" ? (
                  <ul className="space-y-1 font-mono text-[11px]">
                    <li>Mild: alpha 0.75</li>
                    <li>Moderate: alpha 0.50</li>
                    <li>Severe: alpha 0.25</li>
                  </ul>
                ) : (
                  <p>
                    Exact parameter values will appear when Phase 4 experiment metadata is available from the backend.
                  </p>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Section D: Reused ACDC Patient & ED Slice Selection */}
        <div className="lg:col-span-7">
          <StudySelectionPanel
            patients={patients}
            isLoadingPatients={isLoadingPatients}
            patientsError={patientsError}
            onRetryPatients={onRetryPatients}
            selectedPatientId={selectedPatientId}
            selectedSliceIndex={selectedSliceIndex}
            selectedPatient={selectedPatient}
            selectedSliceMeta={selectedSliceMeta}
            slicePreview={slicePreview}
            isLoadingPreview={isLoadingPreview}
            previewError={previewError}
            onRetryPreview={onRetryPreview}
            onSelectPatient={onSelectPatient}
            onSelectSlice={onSelectSlice}
          />
        </div>
      </div>
    </div>
  );
}
