import { useCallback, useEffect, useRef, useState } from "react";
import { executeSegmentationInference } from "@/services/api/inference";
import type { MitigationSpec, SegmentResponse } from "@/types/api";

export type MitigationFamilyId =
  | "family_1_postproc_alone"
  | "family_2_clahe_alone"
  | "family_3_clahe_plus_postproc"
  | "family_4_median_plus_postproc";

export type SupportedCorruptionType =
  | "clean"
  | "gaussian_noise"
  | "gaussian_blur"
  | "contrast_reduction";

export interface MitigationComparisonTarget {
  patientId: string;
  sliceIndex: number;
  familyId: MitigationFamilyId;
  conditionId: string;
  corruptionType: SupportedCorruptionType;
  severity: "none" | "mild" | "moderate" | "severe";
  checkpointId?: string;
  enabled: boolean;
}

export interface MitigationComparisonState {
  isLoading: boolean;
  baselineResult: SegmentResponse | null;
  mitigatedResult: SegmentResponse | null;
  error: Error | null;
  retry: () => void;
}

/** Maps a canonical Phase 5 family ID to its exact backend MitigationSpec flags. */
export function getMitigationSpecForFamily(familyId: MitigationFamilyId): MitigationSpec {
  switch (familyId) {
    case "family_1_postproc_alone":
      return { clahe: false, median: false, morphology: true };
    case "family_2_clahe_alone":
      return { clahe: true, median: false, morphology: false };
    case "family_3_clahe_plus_postproc":
      return { clahe: true, median: false, morphology: true };
    case "family_4_median_plus_postproc":
      return { clahe: false, median: true, morphology: true };
  }
}

/** Fetches aligned unmitigated vs. mitigated single-slice inference with stale-response guards. */
export function useMitigationComparison({
  patientId,
  sliceIndex,
  familyId,
  conditionId,
  corruptionType,
  severity,
  checkpointId = "canonical_50epoch",
  enabled,
}: MitigationComparisonTarget): MitigationComparisonState {
  const [baselineResult, setBaselineResult] = useState<SegmentResponse | null>(null);
  const [mitigatedResult, setMitigatedResult] = useState<SegmentResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  const requestSeqRef = useRef(0);
  const targetKeyRef = useRef("");

  const retry = useCallback(() => {
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const activeTargetKey = `${patientId}|${sliceIndex}|${familyId}|${conditionId}|${corruptionType}|${severity}|${checkpointId}`;
    targetKeyRef.current = activeTargetKey;

    if (!enabled || !patientId || sliceIndex < 0 || !conditionId) {
      setIsLoading(false);
      setBaselineResult(null);
      setMitigatedResult(null);
      setError(null);
      return undefined;
    }

    const seq = requestSeqRef.current + 1;
    requestSeqRef.current = seq;
    const controller = new AbortController();

    setIsLoading(true);
    setError(null);
    setBaselineResult(null);
    setMitigatedResult(null);

    const corruptionPayload =
      corruptionType === "clean"
        ? ({ type: "clean" } as const)
        : ({
            type: corruptionType,
            severity: severity === "none" ? "severe" : severity,
          } as const);

    const mitigationPayload = getMitigationSpecForFamily(familyId);

    async function loadPair() {
      try {
        const baselinePromise = executeSegmentationInference(
          {
            patient_id: patientId,
            slice_index: sliceIndex,
            checkpoint_id: checkpointId,
            corruption: corruptionPayload,
            mitigation: { clahe: false, median: false, morphology: false },
          },
          controller.signal
        );

        const mitigatedPromise = executeSegmentationInference(
          {
            patient_id: patientId,
            slice_index: sliceIndex,
            checkpoint_id: checkpointId,
            corruption: corruptionPayload,
            mitigation: mitigationPayload,
          },
          controller.signal
        );

        const [baseRes, mitRes] = await Promise.all([baselinePromise, mitigatedPromise]);
        if (requestSeqRef.current !== seq || targetKeyRef.current !== activeTargetKey) {
          return;
        }
        setBaselineResult(baseRes);
        setMitigatedResult(mitRes);
        setIsLoading(false);
      } catch (err) {
        if (requestSeqRef.current !== seq) {
          return;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setBaselineResult(null);
        setMitigatedResult(null);
        setError(
          err instanceof Error
            ? err
            : new Error("Failed to execute paired baseline vs. mitigated slice inference.")
        );
        setIsLoading(false);
      }
    }

    void loadPair();
    return () => {
      controller.abort();
    };
  }, [
    patientId,
    sliceIndex,
    familyId,
    conditionId,
    corruptionType,
    severity,
    checkpointId,
    enabled,
    reloadNonce,
  ]);

  const expectedMit = getMitigationSpecForFamily(familyId);
  const matchesTarget =
    baselineResult?.metadata.patient_id === patientId &&
    baselineResult?.metadata.slice_index === sliceIndex &&
    mitigatedResult?.metadata.patient_id === patientId &&
    mitigatedResult?.metadata.slice_index === sliceIndex &&
    mitigatedResult?.metadata.applied_corruption.family === corruptionType &&
    mitigatedResult?.metadata.applied_mitigation.clahe === expectedMit.clahe &&
    mitigatedResult?.metadata.applied_mitigation.median === expectedMit.median &&
    mitigatedResult?.metadata.applied_mitigation.morphology === expectedMit.morphology;

  return {
    isLoading,
    baselineResult: matchesTarget ? baselineResult : null,
    mitigatedResult: matchesTarget ? mitigatedResult : null,
    error,
    retry,
  };
}
