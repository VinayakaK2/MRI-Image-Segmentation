import { useCallback, useEffect, useRef, useState } from "react";
import { executeSegmentationInference } from "@/services/api/inference";
import type { SegmentRequest, SegmentResponse } from "@/types/api";

export type InferenceLifecycleStage =
  | "idle"
  | "submitting"
  | "running"
  | "completed"
  | "error";

interface UseSegmentationState {
  stage: InferenceLifecycleStage;
  result: SegmentResponse | null;
  error: Error | null;
}

/** Synchronous inference controller preventing stale responses from overwriting current patient/slice selection. */
export function useSegmentationInference() {
  const [state, setState] = useState<UseSegmentationState>({
    stage: "idle",
    result: null,
    error: null,
  });

  const activeRequestIdRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  const abortInFlight = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  // Invalidate active inference and any displayed result whenever patient/slice changes
  const resetResult = useCallback(() => {
    activeRequestIdRef.current += 1;
    abortInFlight();
    setState({ stage: "idle", result: null, error: null });
  }, [abortInFlight]);

  useEffect(() => {
    return () => {
      abortInFlight();
    };
  }, [abortInFlight]);

  const runSegmentation = useCallback(
    async (request: SegmentRequest): Promise<SegmentResponse | null> => {
      abortInFlight();
      const requestId = activeRequestIdRef.current + 1;
      activeRequestIdRef.current = requestId;

      const controller = new AbortController();
      abortControllerRef.current = controller;

      setState((prev) => ({
        stage: "submitting",
        result: prev.result,
        error: null,
      }));

      // Transition from synchronous submission acknowledgment to active execution phase
      const phaseTimer = window.setTimeout(() => {
        if (activeRequestIdRef.current === requestId) {
          setState((prev) =>
            prev.stage === "submitting" ? { ...prev, stage: "running" } : prev
          );
        }
      }, 60);

      try {
        const data = await executeSegmentationInference(request, controller.signal);
        window.clearTimeout(phaseTimer);
        if (activeRequestIdRef.current !== requestId) {
          return null;
        }
        abortControllerRef.current = null;
        setState({ stage: "completed", result: data, error: null });
        return data;
      } catch (err) {
        window.clearTimeout(phaseTimer);
        if (activeRequestIdRef.current !== requestId) {
          return null;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          setState({ stage: "idle", result: null, error: null });
          return null;
        }
        abortControllerRef.current = null;
        const normalizedError =
          err instanceof Error ? err : new Error("Inference execution failed.");
        setState((prev) => ({
          stage: "error",
          result:
            prev.result &&
            prev.result.metadata.patient_id === request.patient_id &&
            prev.result.metadata.slice_index === request.slice_index
              ? prev.result
              : null,
          error: normalizedError,
        }));
        return null;
      }
    },
    [abortInFlight]
  );

  return {
    stage: state.stage,
    isRunning: state.stage === "submitting" || state.stage === "running",
    result: state.result,
    error: state.error,
    runSegmentation,
    resetResult,
  };
}
