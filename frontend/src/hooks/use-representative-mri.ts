import { useQuery } from "@tanstack/react-query";
import { executeSegmentationInference } from "@/services/api/inference";
import type { CorruptionSpec } from "@/types/api";

export const REPRESENTATIVE_SLICE = {
  patientId: "patient004",
  sliceIndex: 5,
  checkpointId: "canonical_50epoch",
} as const;

/** Fetches a verified representative ACDC ED slice & model prediction via POST /api/v1/inference/segment. */
export function useRepresentativeMri(corruption: CorruptionSpec = { type: "clean" }, enabled = true) {
  return useQuery({
    queryKey: [
      "representative-mri",
      REPRESENTATIVE_SLICE.patientId,
      REPRESENTATIVE_SLICE.sliceIndex,
      corruption.type,
      corruption.severity ?? "none",
    ],
    queryFn: ({ signal }) =>
      executeSegmentationInference(
        {
          patient_id: REPRESENTATIVE_SLICE.patientId,
          slice_index: REPRESENTATIVE_SLICE.sliceIndex,
          checkpoint_id: REPRESENTATIVE_SLICE.checkpointId,
          corruption,
          mitigation: { clahe: false, median: false, morphology: false },
        },
        signal
      ),
    enabled,
    staleTime: Number.POSITIVE_INFINITY,
    retry: 1,
  });
}
