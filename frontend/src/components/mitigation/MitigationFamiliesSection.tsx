import { CheckCircle2 } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { StudySelectionPanel } from "@/components/segmentation/StudySelectionPanel";
import {
  formatConditionDisplayName,
  MITIGATION_FAMILY_META,
  MITIGATION_FAMILY_ORDER,
} from "@/components/mitigation/mitigation-metadata";
import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import type {
  Phase5FamilyGroup,
  Phase5HypothesisRecord,
  Phase5Payload,
  SelectedSlicePreview,
  SliceMetadataItem,
  TestPatientItem,
} from "@/types/api";
import { formatScore, formatSignedDelta } from "@/utils/formatters";

interface MitigationFamiliesSectionProps {
  phase5: Phase5Payload | null | undefined;
  selectedFamilyId: MitigationFamilyId;
  onSelectFamily: (familyId: MitigationFamilyId) => void;
  selectedConditionId: string;
  onSelectCondition: (conditionId: string) => void;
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

/** Sections B & C Controls: Four Mitigation Families + Canonical Hypothesis & Patient/Slice Selection. */
export function MitigationFamiliesSection({
  phase5,
  selectedFamilyId,
  onSelectFamily,
  selectedConditionId,
  onSelectCondition,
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
}: MitigationFamiliesSectionProps) {
  const activeFamilyGroup: Phase5FamilyGroup | undefined = phase5?.available
    ? phase5.families.find((f) => f.family_id === selectedFamilyId)
    : undefined;
  const activeHypotheses: Phase5HypothesisRecord[] = activeFamilyGroup?.hypotheses ?? [];
  const activeHypothesis =
    activeHypotheses.find((h) => h.condition_id === selectedConditionId) ?? null;
  const activeMeta = MITIGATION_FAMILY_META[selectedFamilyId];

  return (
    <div className="space-y-8">
      {/* SECTION B — Four Mitigation Families */}
      <section aria-labelledby="mitigation-families-heading" className="space-y-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 id="mitigation-families-heading" className="text-lg font-semibold text-ink">
              Four Canonical Mitigation Families
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Select a Phase 5 family to inspect its processing sequence, canonical hypotheses, and clinical impact.
            </p>
          </div>
          <span className="text-xs font-medium text-ink-secondary">
            19 primary hypotheses total (m = 10 + 3 + 3 + 3)
          </span>
        </div>

        <div
          className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4"
          role="radiogroup"
          aria-label="Phase 5 mitigation experiment families"
        >
          {MITIGATION_FAMILY_ORDER.map((familyId) => {
            const meta = MITIGATION_FAMILY_META[familyId];
            const familyGroup = phase5?.available
              ? phase5.families.find((f) => f.family_id === familyId)
              : undefined;
            const hypothesisCount =
              familyGroup?.hypothesis_count_m ??
              (familyId === "family_1_postproc_alone" ? 10 : 3);
            const active = selectedFamilyId === familyId;

            return (
              <button
                key={familyId}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => onSelectFamily(familyId)}
                className={`group flex h-full flex-col justify-between rounded-2xl border p-5 text-left transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  active
                    ? "border-accent bg-surface shadow-sm ring-1 ring-accent/25"
                    : "border-border-subtle/85 bg-surface hover:border-accent/55"
                }`}
              >
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div className="space-y-1">
                      <span className="inline-block text-[11px] font-medium text-ink-secondary">
                        {meta.stageKind} · {hypothesisCount} hypotheses
                      </span>
                      <div className="text-sm font-semibold text-ink">{meta.shortTitle}</div>
                    </div>
                    {active ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                    ) : (
                      <span
                        className="mt-0.5 h-4 w-4 shrink-0 rounded-full border border-border-subtle"
                        aria-hidden="true"
                      />
                    )}
                  </div>

                  <p className="text-xs leading-relaxed text-ink-secondary">{meta.purpose}</p>
                </div>

                <div className="mt-4 border-t border-border-subtle/60 pt-3">
                  <div className="text-[11px] font-medium text-ink-secondary">Observed outcome</div>
                  <p className="mt-1 text-xs leading-relaxed text-ink">{meta.outcomeSummary}</p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* SECTION C CONTROLS — Hypothesis Selector + Patient/Slice Selector */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section
          aria-labelledby="mitigation-hypothesis-select-heading"
          className="flex flex-col justify-between space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-6 lg:col-span-6"
        >
          <div className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2
                  id="mitigation-hypothesis-select-heading"
                  className="text-base font-semibold text-ink"
                >
                  Selected Pipeline &amp; Condition
                </h2>
                <p className="mt-0.5 text-xs text-ink-secondary">{activeMeta.fullName}</p>
              </div>
              <StatusBadge tone={activeMeta.outcomeTone}>
                <span>
                  {activeFamilyGroup?.hypothesis_count_m ??
                    (selectedFamilyId === "family_1_postproc_alone" ? 10 : 3)}{" "}
                  canonical hypotheses
                </span>
              </StatusBadge>
            </div>

            {phase5?.available && activeHypotheses.length > 0 ? (
              <div>
                <label
                  htmlFor="mitigation-condition-select"
                  className="block text-xs font-medium text-ink-secondary"
                >
                  Tested Image-Quality Condition ({activeHypotheses.length} in family)
                </label>
                <select
                  id="mitigation-condition-select"
                  value={selectedConditionId}
                  onChange={(e) => onSelectCondition(e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-border-subtle bg-surface px-3.5 py-2 text-xs font-medium text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  {activeHypotheses.map((h) => (
                    <option key={h.condition_id} value={h.condition_id}>
                      {formatConditionDisplayName(h.condition_id)} — Δ{" "}
                      {formatSignedDelta(h.mean_difference, 4)}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <div className="rounded-xl border border-border-subtle/70 bg-surface-secondary/30 p-3 text-xs text-ink-secondary">
                Canonical Phase 5 hypothesis list is currently unavailable.
              </div>
            )}

            {/* Processing Sequence Preview */}
            <div className="space-y-2 border-t border-border-subtle/60 pt-3">
              <div className="text-[11px] font-medium text-ink-secondary">
                Family Processing Sequence
              </div>
              <ol className="flex flex-wrap items-center gap-1.5 text-xs">
                {activeMeta.sequenceSteps.map((stepLabel, idx) => (
                  <li key={stepLabel} className="inline-flex items-center gap-1.5">
                    <span className="rounded-lg border border-border-subtle/80 bg-surface-secondary/35 px-2.5 py-1 text-[11px] font-medium text-ink">
                      {idx + 1}. {stepLabel}
                    </span>
                    {idx < activeMeta.sequenceSteps.length - 1 && (
                      <span className="text-ink-secondary" aria-hidden="true">
                        →
                      </span>
                    )}
                  </li>
                ))}
              </ol>
            </div>
          </div>

          {activeHypothesis && (
            <div className="rounded-xl border border-border-subtle/70 bg-surface-secondary/25 px-3.5 py-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium text-ink">
                  Canonical Cohort Result (n={activeHypothesis.n_patients})
                </span>
                <span className="font-mono text-ink tabular-nums">
                  {formatScore(activeHypothesis.mean_baseline_dice, 4)} →{" "}
                  {formatScore(activeHypothesis.mean_mitigated_dice, 4)} (
                  {formatSignedDelta(activeHypothesis.mean_difference, 4)})
                </span>
              </div>
              <p className="mt-1 text-[11px] text-ink-secondary">
                Family-local Holm p = {activeHypothesis.paired_t_pvalue_holm.toExponential(2)} ·{" "}
                {activeHypothesis.correction_family_scope}
              </p>
            </div>
          )}
        </section>

        <div className="lg:col-span-6">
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
