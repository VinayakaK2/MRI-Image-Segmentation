import { fetchApiJson } from "@/services/api/client";
import type { PatientsResponse } from "@/types/api";

/** Fetches the held-out 15-patient ACDC test cohort metadata from GET /api/v1/patients. */
export async function getTestPatients(signal?: AbortSignal): Promise<PatientsResponse> {
  return fetchApiJson<PatientsResponse>("/api/v1/patients", { signal });
}

/** Fetches a specific held-out test patient slice preview and GT availability via GET /api/v1/patients. */
export async function getSlicePreview(
  patientId: string,
  sliceIndex: number,
  signal?: AbortSignal
): Promise<PatientsResponse> {
  const params = new URLSearchParams({
    patient_id: patientId,
    slice_index: String(sliceIndex),
  });
  return fetchApiJson<PatientsResponse>(`/api/v1/patients?${params.toString()}`, {
    signal,
    timeoutMs: 15000,
  });
}
