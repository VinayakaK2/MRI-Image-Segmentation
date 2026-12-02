import { useQuery } from "@tanstack/react-query";
import { getSlicePreview, getTestPatients } from "@/services/api/patients";

/** Fetches the 15-patient held-out ACDC test cohort from GET /api/v1/patients. */
export function usePatients() {
  return useQuery({
    queryKey: ["patients"],
    queryFn: ({ signal }) => getTestPatients(signal),
    staleTime: 60000,
    retry: 1,
  });
}

/** Fetches the real source MRI preview and GT metadata for a selected test patient slice. */
export function useSlicePreview(patientId: string | null, sliceIndex: number | null) {
  const enabled = Boolean(patientId && sliceIndex !== null && sliceIndex >= 0);
  return useQuery({
    queryKey: ["slice-preview", patientId, sliceIndex],
    queryFn: ({ signal }) => getSlicePreview(patientId as string, sliceIndex as number, signal),
    enabled,
    staleTime: 60000,
    retry: 1,
  });
}
