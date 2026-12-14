import { useEffect, useMemo, useState } from "react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { ViewerRenderMode } from "@/components/segmentation/MedicalImageViewer";
import { PreprocessingInspectionPanel } from "@/components/segmentation/PreprocessingInspectionPanel";
import { QualityComparisonPanel } from "@/components/segmentation/QualityComparisonPanel";
import {
  SegmentationConfigPanel,
  type SegmentationFormConfig,
} from "@/components/segmentation/SegmentationConfigPanel";
import { SegmentationMetricsPanel } from "@/components/segmentation/SegmentationMetricsPanel";
import { SegmentationPipelineTimeline } from "@/components/segmentation/SegmentationPipelineTimeline";
import {
  SegmentationResultViewer,
  type CoordinateSpaceOption,
  type MaskSourceStageOption,
} from "@/components/segmentation/SegmentationResultViewer";
import { StudySelectionPanel } from "@/components/segmentation/StudySelectionPanel";
import { useHealth } from "@/hooks/use-health";
import { useOverview } from "@/hooks/use-overview";
import { usePatients, useSlicePreview } from "@/hooks/use-patients";
import { useSegmentationInference } from "@/hooks/use-segmentation";
import type { SegmentRequest } from "@/types/api";
import { DEFAULT_CLASS_VISIBILITY, type ClassVisibilityMap } from "@/utils/mask-canvas";

const INITIAL_CONFIG: SegmentationFormConfig = {
  checkpointId: "canonical_50epoch",
  corruptionType: "clean",
  severity: "moderate",
  noiseSeed: "",
  restorationMode: "none",
  morphology: false,
};

/** Page 2 — MRI Segmentation Workspace backed strictly by ACDC test cohort & synchronous inference. */
export function SegmentationPage() {
  const healthQuery = useHealth();
  const overviewQuery = useOverview();
  const patientsQuery = usePatients();

  const patients = patientsQuery.data?.patients ?? [];
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(null);
  const [selectedSliceIndex, setSelectedSliceIndex] = useState<number | null>(null);
  const [config, setConfig] = useState<SegmentationFormConfig>(INITIAL_CONFIG);

  const [viewerMode, setViewerMode] = useState<ViewerRenderMode>("original");
  const [viewerSpace, setViewerSpace] = useState<CoordinateSpaceOption>("display_space");
  const [maskSourceStage, setMaskSourceStage] = useState<MaskSourceStageOption>("final");
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.7);
  const [classVisibility, setClassVisibility] = useState<ClassVisibilityMap>(
    DEFAULT_CLASS_VISIBILITY
  );

  const {
    stage: inferenceStage,
    isRunning,
    result,
    error: inferenceError,
    runSegmentation,
    resetResult,
  } = useSegmentationInference();

  // Initialize patient/slice selection from verified API cohort once loaded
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

  // Discard stale results whenever patient or slice selection changes
  const handleSelectPatient = (nextPatientId: string) => {
    resetResult();
    if (!nextPatientId) {
      setSelectedPatientId(null);
      setSelectedSliceIndex(null);
      setViewerMode("original");
      return;
    }
    const nextPatient = patients.find((p) => p.patient_id === nextPatientId);
    const nextSlice =
      nextPatient?.slices.find((s) => s.has_foreground)?.slice_index ??
      nextPatient?.available_slice_indices[0] ??
      null;
    setSelectedPatientId(nextPatientId);
    setSelectedSliceIndex(nextSlice);
    setViewerMode("original");
    setMaskSourceStage("final");
  };

  const handleSelectSlice = (nextSliceIndex: number) => {
    resetResult();
    setSelectedSliceIndex(nextSliceIndex);
    setViewerMode((prev) => (prev === "ground_truth" ? "ground_truth" : "original"));
    setMaskSourceStage("final");
  };

  const handleToggleClass = (classId: 0 | 1 | 2 | 3) => {
    setClassVisibility((prev) => ({
      ...prev,
      [classId]: !prev[classId],
    }));
  };

  const handleRunSegmentation = async () => {
    if (!selectedPatientId || selectedSliceIndex === null) {
      return;
    }

    const parsedSeed =
      config.corruptionType === "gaussian_noise" && config.noiseSeed.trim() !== ""
        ? Number.parseInt(config.noiseSeed.trim(), 10)
        : undefined;

    const payload: SegmentRequest = {
      patient_id: selectedPatientId,
      slice_index: selectedSliceIndex,
      checkpoint_id: config.checkpointId,
      corruption:
        config.corruptionType === "clean"
          ? { type: "clean" }
          : {
              type: config.corruptionType,
              severity: config.severity,
              ...(parsedSeed !== undefined && Number.isFinite(parsedSeed) && parsedSeed >= 0
                ? { seed: parsedSeed }
                : {}),
            },
      mitigation: {
        clahe: config.restorationMode === "clahe",
        median: config.restorationMode === "median",
        morphology: config.morphology,
      },
    };

    const nextResult = await runSegmentation(payload);
    if (nextResult) {
      setMaskSourceStage("final");
      setViewerMode((prev) => (prev === "original" ? "overlay" : prev));
    }
  };

  const handleCancelInference = () => {
    resetResult();
  };

  const activeResult =
    result &&
    result.metadata.patient_id === selectedPatientId &&
    result.metadata.slice_index === selectedSliceIndex
      ? result
      : null;

  const checkpoints = overviewQuery.data?.checkpoints ?? [];
  const activeConditionLabel =
    config.corruptionType === "clean"
      ? "Clean Baseline"
      : `${config.corruptionType.replace(/_/g, " ")} (${config.severity})`;

  return (
    <div className="mx-auto max-w-[1160px] space-y-8 pb-16 pt-1 sm:space-y-10">
      {/* Workspace Header */}
      <header className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl space-y-1.5">
          <h1 className="text-2xl font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
            Cardiac MRI Segmentation
          </h1>
          <p className="text-[15px] leading-relaxed text-ink-secondary">
            Inspect cardiac anatomy, compare reference contours with model-generated segmentation, and examine the effects of image-quality variations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="accent">
            {overviewQuery.data?.model.architecture ?? "LightweightUNet2D"}
          </StatusBadge>
          {selectedPatientId && selectedSliceIndex !== null && (
            <StatusBadge tone="neutral">
              {selectedPatientId} · Slice {selectedSliceIndex}
            </StatusBadge>
          )}
          <StatusBadge tone={config.corruptionType === "clean" ? "neutral" : "warning"}>
            <span className="capitalize">{activeConditionLabel}</span>
          </StatusBadge>
        </div>
      </header>

      {/* Top Horizontal Clinical Control Deck (Study Selection + Quality/Run side-by-side) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <StudySelectionPanel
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
        </div>

        <div className="lg:col-span-6">
          <SegmentationConfigPanel
            model={overviewQuery.data?.model}
            checkpoints={checkpoints}
            health={healthQuery.data}
            config={config}
            onChangeConfig={setConfig}
            canRun={Boolean(selectedPatientId && selectedSliceIndex !== null && !previewQuery.error)}
            isRunning={isRunning}
            lifecycleStage={inferenceStage}
            onRunSegmentation={() => void handleRunSegmentation()}
            onCancelSegmentation={handleCancelInference}
            error={inferenceError}
          />
        </div>
      </div>

      {/* Primary Centerpiece: Full-Width MRI Inspection Workspace */}
      <SegmentationResultViewer
        slicePreview={slicePreview}
        isLoadingPreview={previewQuery.isLoading}
        result={activeResult}
        mode={viewerMode}
        onChangeMode={setViewerMode}
        space={viewerSpace}
        onChangeSpace={setViewerSpace}
        maskSourceStage={maskSourceStage}
        onChangeMaskSourceStage={setMaskSourceStage}
        opacity={overlayOpacity}
        onChangeOpacity={setOverlayOpacity}
        classVisibility={classVisibility}
        onToggleClass={handleToggleClass}
      />

      {/* Supporting Views & Technical Transparency (Rendered in full spacious width when result exists) */}
      {activeResult && (
        <div className="space-y-8 sm:space-y-10">
          <QualityComparisonPanel result={activeResult} />

          <SegmentationMetricsPanel result={activeResult} />

          <SegmentationPipelineTimeline
            result={activeResult}
            onInspectStageMode={(nextMode, useRaw, nextSpace) => {
              setViewerMode(nextMode);
              setMaskSourceStage(useRaw ? "raw" : "final");
              if (nextSpace) {
                setViewerSpace(nextSpace);
              }
            }}
          />

          <PreprocessingInspectionPanel
            stages={activeResult.preprocessing_stages}
            geometry={activeResult.geometry}
          />
        </div>
      )}
    </div>
  );
}
