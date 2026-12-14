import { useEffect, useMemo, useState } from "react";
import { ErrorStatePanel } from "@/components/common/StateMessage";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Phase4AnatomicalImpactSection } from "@/components/robustness/Phase4AnatomicalImpactSection";
import { Phase4MethodologySection } from "@/components/robustness/Phase4MethodologySection";
import { Phase4PerformanceSection } from "@/components/robustness/Phase4PerformanceSection";
import { Phase4StatisticalEvidenceSection } from "@/components/robustness/Phase4StatisticalEvidenceSection";
import { RobustnessComparisonWorkspace } from "@/components/robustness/RobustnessComparisonWorkspace";
import { RobustnessControlPanel } from "@/components/robustness/RobustnessControlPanel";
import { useExperiments } from "@/hooks/use-experiments";
import { useHealth } from "@/hooks/use-health";
import { useOverview } from "@/hooks/use-overview";
import { usePatients, useSlicePreview } from "@/hooks/use-patients";
import {
  useRobustnessComparison,
  type RobustnessFamilyId,
  type RobustnessSeverityId,
} from "@/hooks/use-robustness-comparison";

/** Phase 4 Image Quality & Segmentation Performance Explorer (/robustness). */
export function RobustnessPage() {
  const healthQuery = useHealth();
  const overviewQuery = useOverview();
  const experimentsQuery = useExperiments({ phase: 4 });
  const patientsQuery = usePatients();

  const [selectedFamily, setSelectedFamily] = useState<RobustnessFamilyId>("gaussian_blur");
  const [selectedSeverity, setSelectedSeverity] = useState<RobustnessSeverityId>("severe");

  const patients = patientsQuery.data?.patients ?? [];
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(null);
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number | null>(null);

  // Initialize default ACDC patient & foreground slice once cohort loads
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

  const phase4 = experimentsQuery.data?.phase4;

  const selectedCondition = useMemo(() => {
    if (!phase4?.available) {
      return null;
    }
    return (
      phase4.conditions.find(
        (c) => c.family === selectedFamily && c.severity === selectedSeverity
      ) ?? null
    );
  }, [phase4, selectedFamily, selectedSeverity]);

  // Execute paired Clean vs Corrupted exploratory inference whenever selection & condition are valid
  const backendReady = Boolean(
    healthQuery.data?.status === "ok" && healthQuery.data?.model_initialized
  );
  const canExecuteComparison = Boolean(
    backendReady &&
      selectedPatientId &&
      selectedSliceIndex !== null &&
      !previewQuery.error &&
      (!phase4?.available || selectedCondition !== null)
  );

  const comparison = useRobustnessComparison({
    patientId: selectedPatientId ?? "",
    sliceIndex: selectedSliceIndex ?? -1,
    family: selectedFamily,
    severity: selectedSeverity,
    enabled: canExecuteComparison,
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

  const handleSelectSlice = (nextSliceIndex: number) => {
    setSelectedSliceIndex(nextSliceIndex);
  };

  return (
    <div className="mx-auto max-w-[1160px] space-y-10 pb-16 pt-1 sm:space-y-12">
      {/* SECTION A — Page Introduction */}
      <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-3xl space-y-2">
          <h1 className="text-2xl font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
            Image Quality &amp; Segmentation Performance
          </h1>
          <p className="text-[15px] leading-relaxed text-ink-secondary">
            Explore how controlled changes in cardiac MRI image quality affect the model&apos;s ability to identify and reproduce cardiac anatomical structures.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="accent">Frozen Epoch 44 Checkpoint</StatusBadge>
          <StatusBadge tone="neutral">ED Phase · 15 Patients · 3 Variations</StatusBadge>
        </div>
      </header>

      {/* Experiments Artifact Error Banner if Backend Unreachable */}
      {experimentsQuery.isError && (
        <ErrorStatePanel
          title="Unable to load Phase 4 robustness experiment artifacts"
          message={
            experimentsQuery.error instanceof Error
              ? experimentsQuery.error.message
              : "Failed to load GET /api/v1/experiments?phase=4."
          }
          onRetry={() => void experimentsQuery.refetch()}
          isRetrying={experimentsQuery.isFetching}
        />
      )}

      {/* SECTIONS B, C & D — Family, Severity, and Patient/Slice Controls */}
      <RobustnessControlPanel
        selectedFamily={selectedFamily}
        onSelectFamily={setSelectedFamily}
        selectedSeverity={selectedSeverity}
        onSelectSeverity={setSelectedSeverity}
        phase4={phase4}
        selectedCondition={selectedCondition}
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
        onSelectSlice={handleSelectSlice}
      />

      {/* SECTIONS E & F — Enlarged Synchronized Clean vs. Corrupted MRI & Segmentation Comparison */}
      <RobustnessComparisonWorkspace
        selectedFamily={selectedFamily}
        selectedSeverity={selectedSeverity}
        cleanResult={comparison.cleanResult}
        corruptedResult={comparison.corruptedResult}
        isLoading={comparison.isLoading || previewQuery.isLoading}
        error={comparison.error}
        onRetry={comparison.retry}
        hasSelection={Boolean(selectedPatientId && selectedSliceIndex !== null)}
        backendReady={backendReady}
        conditionAvailable={!phase4?.available || selectedCondition !== null}
      />

      {/* SECTION G — Canonical Phase 4 Cohort Performance Impact */}
      <Phase4PerformanceSection
        phase4={phase4}
        selectedFamily={selectedFamily}
        selectedSeverity={selectedSeverity}
      />

      {/* SECTION H — Anatomical Structure Impact (RV, MYO, LV) */}
      <Phase4AnatomicalImpactSection
        phase4={phase4}
        selectedFamily={selectedFamily}
        selectedSeverity={selectedSeverity}
        selectedCondition={selectedCondition}
      />

      {/* SECTION I — Statistical Evidence (Collapsed by Default) */}
      <Phase4StatisticalEvidenceSection phase4={phase4} />

      {/* SECTION J — Methodology & Limitations (Expandable) */}
      <Phase4MethodologySection overview={overviewQuery.data} phase4={phase4} />
    </div>
  );
}
