import { useEffect, useMemo, useState } from "react";
import { ErrorStatePanel } from "@/components/common/StateMessage";
import { StatusBadge } from "@/components/common/StatusBadge";
import {
  formatConditionDisplayName,
  pickDefaultHypothesis,
} from "@/components/mitigation/mitigation-metadata";
import { MitigationComparisonWorkspace } from "@/components/mitigation/MitigationComparisonWorkspace";
import { MitigationFamiliesSection } from "@/components/mitigation/MitigationFamiliesSection";
import { Phase5ExplorerAndEvidenceSection } from "@/components/mitigation/Phase5ExplorerAndEvidenceSection";
import { Phase5FindingsAndForensicsSection } from "@/components/mitigation/Phase5FindingsAndForensicsSection";
import { Phase5PerformanceSection } from "@/components/mitigation/Phase5PerformanceSection";
import { useExperiments } from "@/hooks/use-experiments";
import { useHealth } from "@/hooks/use-health";
import {
  type MitigationFamilyId,
  type SupportedCorruptionType,
  useMitigationComparison,
} from "@/hooks/use-mitigation-comparison";
import { useOverview } from "@/hooks/use-overview";
import { usePatients, useSlicePreview } from "@/hooks/use-patients";

/** Maps canonical Phase 5 family+severity metadata onto typed inference request values. */
function resolveCorruptionRequestArgs(
  conditionFamily: string | undefined,
  severity: string | undefined
): {
  corruptionType: SupportedCorruptionType;
  severity: "none" | "mild" | "moderate" | "severe";
} {
  const family: SupportedCorruptionType =
    conditionFamily === "gaussian_noise" ||
    conditionFamily === "gaussian_blur" ||
    conditionFamily === "contrast_reduction"
      ? conditionFamily
      : "clean";
  const sev: "none" | "mild" | "moderate" | "severe" =
    severity === "mild" || severity === "moderate" || severity === "severe"
      ? severity
      : "none";
  return { corruptionType: family, severity: sev };
}

/** Phase 5 Segmentation Recovery & Mitigation Explorer (/mitigation). */
export function MitigationPage() {
  const healthQuery = useHealth();
  const overviewQuery = useOverview();
  const experimentsQuery = useExperiments({ phase: 5 });
  const patientsQuery = usePatients();

  const phase5 = experimentsQuery.data?.phase5;

  const [selectedFamilyId, setSelectedFamilyId] = useState<MitigationFamilyId>(
    "family_2_clahe_alone"
  );
  const [selectedConditionId, setSelectedConditionId] = useState<string>(
    "contrast_reduction_severe"
  );

  const patients = patientsQuery.data?.patients ?? [];
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(null);
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number | null>(null);

  // Initialize default held-out ACDC patient and foreground slice once loaded
  useEffect(() => {
    if (selectedPatientId !== null || patients.length === 0) {
      return;
    }
    const firstPatient = patients[0];
    const preferredSlice =
      firstPatient.slices.find((s) => s.has_foreground && s.slice_index >= 2)?.slice_index ??
      firstPatient.available_slice_indices[0] ??
      null;
    setSelectedPatientId(firstPatient.patient_id);
    setSelectedSliceIndex(preferredSlice);
  }, [patients, selectedPatientId]);

  const activeFamilyGroup = useMemo(
    () => phase5?.families.find((f) => f.family_id === selectedFamilyId),
    [phase5, selectedFamilyId]
  );

  // Ensure selectedConditionId stays synchronized with valid canonical conditions in the active family
  useEffect(() => {
    if (!activeFamilyGroup || activeFamilyGroup.hypotheses.length === 0) {
      return;
    }
    const exists = activeFamilyGroup.hypotheses.some(
      (h) => h.condition_id === selectedConditionId
    );
    if (!exists) {
      const def = pickDefaultHypothesis(activeFamilyGroup, selectedFamilyId);
      if (def) {
        setSelectedConditionId(def.condition_id);
      }
    }
  }, [activeFamilyGroup, selectedConditionId, selectedFamilyId]);

  const handleSelectFamily = (nextFamilyId: MitigationFamilyId) => {
    setSelectedFamilyId(nextFamilyId);
    const nextGroup = phase5?.families.find((f) => f.family_id === nextFamilyId);
    const nextDefault = pickDefaultHypothesis(nextGroup, nextFamilyId);
    if (nextDefault) {
      setSelectedConditionId(nextDefault.condition_id);
    }
  };

  const selectedHypothesis = useMemo(
    () =>
      activeFamilyGroup?.hypotheses.find((h) => h.condition_id === selectedConditionId) ?? null,
    [activeFamilyGroup, selectedConditionId]
  );

  const selectedPatient = useMemo(
    () => patients.find((p) => p.patient_id === selectedPatientId) ?? null,
    [patients, selectedPatientId]
  );

  const selectedSliceMeta = useMemo(() => {
    if (!selectedPatient || selectedSliceIndex === null) {
      return null;
    }
    return selectedPatient.slices.find((s) => s.slice_index === selectedSliceIndex) ?? null;
  }, [selectedPatient, selectedSliceIndex]);

  const previewQuery = useSlicePreview(selectedPatientId, selectedSliceIndex);
  const slicePreview = previewQuery.data?.selected_slice_preview ?? null;

  const { corruptionType, severity } = resolveCorruptionRequestArgs(
    selectedHypothesis?.condition_family,
    selectedHypothesis?.severity
  );

  const backendReady = Boolean(
    healthQuery.data?.status === "ok" && healthQuery.data?.model_initialized
  );
  const canRunComparison = Boolean(
    backendReady &&
      selectedPatientId &&
      selectedSliceIndex !== null &&
      !previewQuery.error &&
      selectedHypothesis !== null
  );

  const comparison = useMitigationComparison({
    patientId: selectedPatientId ?? "",
    sliceIndex: selectedSliceIndex ?? -1,
    familyId: selectedFamilyId,
    conditionId: selectedConditionId,
    corruptionType,
    severity,
    enabled: canRunComparison,
  });

  const handleSelectPatient = (nextPatientId: string) => {
    if (!nextPatientId) {
      setSelectedPatientId(null);
      setSelectedSliceIndex(null);
      return;
    }
    const nextPatient = patients.find((p) => p.patient_id === nextPatientId);
    const nextSlice =
      nextPatient?.slices.find((s) => s.has_foreground)?.slice_index ??
      nextPatient?.available_slice_indices[0] ??
      null;
    setSelectedPatientId(nextPatientId);
    setSelectedSliceIndex(nextSlice);
  };

  return (
    <div className="mx-auto max-w-[1160px] space-y-12 pb-16 pt-1 sm:space-y-14">
      {/* SECTION A — Page Introduction */}
      <header className="space-y-4">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div className="max-w-3xl space-y-2">
            <h1 className="text-2xl font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
              Segmentation Recovery &amp; Mitigation
            </h1>
            <p className="text-[15px] leading-relaxed text-ink-secondary">
              Explore whether image enhancement and segmentation refinement techniques can recover
              model performance under degraded cardiac MRI image conditions.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="accent">Frozen Epoch 44 Checkpoint</StatusBadge>
            <StatusBadge tone="neutral">
              {phase5?.total_primary_hypotheses ?? 19} Phase 5 Hypotheses · 4 Families
            </StatusBadge>
          </div>
        </div>

        <div className="flex flex-wrap gap-x-8 gap-y-2 border-t border-border-subtle/70 pt-3 text-xs text-ink-secondary">
          <span>
            <strong className="font-medium text-ink">Preprocessing:</strong> modifies the input MRI
            image prior to model inference.
          </span>
          <span>
            <strong className="font-medium text-ink">Post-processing:</strong> modifies the predicted
            segmentation mask after U-Net inference.
          </span>
        </div>
      </header>

      {/* Experiments Artifact Error Banner if Backend Unreachable */}
      {experimentsQuery.isError && (
        <ErrorStatePanel
          title="Unable to load Phase 5 mitigation experiment artifacts"
          message={
            experimentsQuery.error instanceof Error
              ? experimentsQuery.error.message
              : "Failed to load GET /api/v1/experiments?phase=5."
          }
          onRetry={() => void experimentsQuery.refetch()}
          isRetrying={experimentsQuery.isFetching}
        />
      )}

      {/* SECTIONS B & C Controls — Four Mitigation Families + Hypothesis & Patient/Slice Selection */}
      <MitigationFamiliesSection
        phase5={phase5}
        selectedFamilyId={selectedFamilyId}
        onSelectFamily={handleSelectFamily}
        selectedConditionId={selectedConditionId}
        onSelectCondition={setSelectedConditionId}
        patients={patients}
        isLoadingPatients={patientsQuery.isLoading}
        patientsError={patientsQuery.error}
        onRetryPatients={() => void patientsQuery.refetch()}
        selectedPatientId={selectedPatientId}
        selectedSliceIndex={selectedSliceIndex}
        selectedPatient={selectedPatient}
        selectedSliceMeta={selectedSliceMeta}
        slicePreview={slicePreview}
        isLoadingPreview={previewQuery.isFetching && !slicePreview}
        previewError={previewQuery.error}
        onRetryPreview={() => void previewQuery.refetch()}
        onSelectPatient={handleSelectPatient}
        onSelectSlice={setSelectedSliceIndex}
      />

      {/* SECTION C — Family-Specific Live Sequence Comparison Workspace */}
      <MitigationComparisonWorkspace
        selectedFamilyId={selectedFamilyId}
        selectedConditionId={selectedConditionId}
        baselineResult={comparison.baselineResult}
        mitigatedResult={comparison.mitigatedResult}
        isLoading={comparison.isLoading || previewQuery.isLoading}
        error={comparison.error}
        onRetry={comparison.retry}
        hasSelection={Boolean(selectedPatientId && selectedSliceIndex !== null)}
        backendReady={backendReady}
      />

      {/* SECTION D — Canonical Phase 5 Before-and-After Performance Comparison */}
      <Phase5PerformanceSection
        phase5={phase5}
        selectedFamilyId={selectedFamilyId}
        selectedConditionId={selectedConditionId}
      />

      {/* SECTIONS E & F — Family-Level Findings & Standalone CLAHE Forensic Investigation */}
      <Phase5FindingsAndForensicsSection
        phase5={phase5}
        selectedFamilyId={selectedFamilyId}
        onSelectFamily={handleSelectFamily}
      />

      {/* SECTIONS G, H & I — Collapsible 19-Hypothesis Explorer, Family-Local Stats & Methodology */}
      <Phase5ExplorerAndEvidenceSection phase5={phase5} overview={overviewQuery.data} />

      <span className="sr-only">
        Active condition: {formatConditionDisplayName(selectedConditionId)}
      </span>
    </div>
  );
}
