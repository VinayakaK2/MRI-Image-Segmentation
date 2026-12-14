import { useCallback, useEffect, useRef, useState } from "react";
import { executeSegmentationInference } from "@/services/api/inference";
import type { SegmentResponse } from "@/types/api";

export type RobustnessFamilyId = "gaussian_noise" | "gaussian_blur" | "contrast_reduction";
export type RobustnessSeverityId = "mild" | "moderate" | "severe";

export interface RobustnessComparisonTarget {
  patientId: string;
  sliceIndex: number;
  family: RobustnessFamilyId;
  severity: RobustnessSeverityId;
  checkpointId?: string;
  enabled: boolean;
}

export interface RobustnessComparisonState {
  isLoading: boolean;
  cleanResult: SegmentResponse | null;
  corruptedResult: SegmentResponse | null;
  error: Error | null;
  retry: () => void;
}

/** Fetches aligned clean and corrupted single-slice inference with strict stale-response cancellation. */
export function useRobustnessComparison({
  patientId,
  sliceIndex,
  family,
  severity,
  checkpointId = "canonical_50epoch",
  enabled,
}: RobustnessComparisonTarget): RobustnessComparisonState {
  const [cleanResult, setCleanResult] = useState<SegmentResponse | null>(null);
  const [corruptedResult, setCorruptedResult] = useState<SegmentResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  const requestSeqRef = useRef(0);

  const retry = useCallback(() => {
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    if (!enabled || !patientId || sliceIndex < 0) {
      setIsLoading(false);
      setCleanResult(null);
      setCorruptedResult(null);
      setError(null);
      return undefined;
    }

    const seq = requestSeqRef.current + 1;
    requestSeqRef.current = seq;
    const controller = new AbortController();

    setIsLoading(true);
    setError(null);
    setCleanResult(null);
    setCorruptedResult(null);

    async function loadPair() {
      try {
        const cleanPromise = executeSegmentationInference(
          {
            patient_id: patientId,
            slice_index: sliceIndex,
            checkpoint_id: checkpointId,
            corruption: { type: "clean" },
            mitigation: { clahe: false, median: false, morphology: false },
          },
          controller.signal
        );
        const corruptPromise = executeSegmentationInference(
          {
            patient_id: patientId,
            slice_index: sliceIndex,
            checkpoint_id: checkpointId,
            corruption: { type: family, severity },
            mitigation: { clahe: false, median: false, morphology: false },
          },
          controller.signal
        );

        const [cleanRes, corruptRes] = await Promise.all([cleanPromise, corruptPromise]);
        if (requestSeqRef.current !== seq) {
          return;
        }
        setCleanResult(cleanRes);
        setCorruptedResult(corruptRes);
        setIsLoading(false);
      } catch (err) {
        if (requestSeqRef.current !== seq) {
          return;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setCleanResult(null);
        setCorruptedResult(null);
        setError(
          err instanceof Error
            ? err
            : new Error("Failed to execute clean and corrupted comparison inference.")
        );
        setIsLoading(false);
      }
    }

    void loadPair();
    return () => {
      controller.abort();
    };
  }, [patientId, sliceIndex, family, severity, checkpointId, enabled, reloadNonce]);

  const matchesTarget =
    cleanResult?.metadata.patient_id === patientId &&
    cleanResult?.metadata.slice_index === sliceIndex &&
    corruptedResult?.metadata.patient_id === patientId &&
    corruptedResult?.metadata.slice_index === sliceIndex &&
    corruptedResult?.metadata.applied_corruption.family === family &&
    corruptedResult?.metadata.applied_corruption.severity === severity;

  return {
    isLoading,
    cleanResult: matchesTarget ? cleanResult : null,
    corruptedResult: matchesTarget ? corruptedResult : null,
    error,
    retry,
  };
}
