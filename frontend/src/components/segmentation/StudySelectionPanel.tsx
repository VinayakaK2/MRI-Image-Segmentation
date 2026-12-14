import { ChevronLeft, ChevronRight, Database, Info } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { ErrorStatePanel, EmptyStatePanel } from "@/components/common/StateMessage";
import type { SelectedSlicePreview, SliceMetadataItem, TestPatientItem } from "@/types/api";

interface StudySelectionPanelProps {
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

/** Section A: Held-out ACDC test patient & ED slice selector with authentic manifest metadata. */
export function StudySelectionPanel({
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
}: StudySelectionPanelProps) {
  if (isLoadingPatients) {
    return (
      <section aria-labelledby="study-selection-heading" className="rounded-card border border-border-subtle bg-surface p-4">
        <h2 id="study-selection-heading" className="text-base font-semibold text-ink">
          Study &amp; Slice Selection
        </h2>
        <div aria-busy="true" className="mt-3 space-y-2.5">
          <div className="h-9 animate-pulse rounded-lg bg-surface-secondary" />
          <div className="h-16 animate-pulse rounded-lg bg-surface-secondary" />
        </div>
      </section>
    );
  }

  if (patientsError) {
    return (
      <section aria-labelledby="study-selection-heading">
        <ErrorStatePanel
          title="Patient cohort unavailable"
          message={patientsError instanceof Error ? patientsError.message : "Failed to load ACDC test patients."}
          onRetry={onRetryPatients}
        />
      </section>
    );
  }

  if (patients.length === 0) {
    return (
      <section aria-labelledby="study-selection-heading">
        <EmptyStatePanel
          title="No held-out test patients available"
          message="GET /api/v1/patients returned an empty test cohort."
        />
      </section>
    );
  }

  const availableIndices = selectedPatient?.available_slice_indices ?? [];
  const currentPos = selectedSliceIndex !== null ? availableIndices.indexOf(selectedSliceIndex) : -1;
  const canStepPrev = currentPos > 0;
  const canStepNext = currentPos >= 0 && currentPos < availableIndices.length - 1;

  return (
    <section aria-labelledby="study-selection-heading" className="flex h-full flex-col justify-between space-y-5 rounded-2xl border border-border-subtle/85 bg-surface p-5 sm:p-6">
      <div className="space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 id="study-selection-heading" className="text-base font-semibold text-ink">
              Examination &amp; Slice Selection
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              ACDC held-out test cohort ({patients.length} patients · End-Diastole frame01)
            </p>
          </div>
          <StatusBadge tone="neutral">
            <Database className="h-3 w-3" aria-hidden="true" />
            <span>Dataset-backed</span>
          </StatusBadge>
        </div>

        {/* Patient Selector */}
        <div>
          <label htmlFor="patient-select" className="block text-xs font-medium text-ink-secondary">
            ACDC Test Patient
          </label>
          <select
            id="patient-select"
            value={selectedPatientId ?? ""}
            onChange={(e) => onSelectPatient(e.target.value)}
            className="mt-1.5 w-full rounded-xl border border-border-subtle bg-surface px-3.5 py-2 text-xs font-medium text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {!selectedPatientId && <option value="">Select a test patient…</option>}
            {patients.map((p) => (
              <option key={p.patient_id} value={p.patient_id}>
                {p.patient_id} · {p.pathology_group} · {p.slice_count} ED slices ({p.raw_slice_shape[0]}×{p.raw_slice_shape[1]})
              </option>
            ))}
          </select>
        </div>

        {/* Slice Index Strip */}
        {!selectedPatient ? (
          <p className="text-xs text-ink-secondary">
            Choose an ACDC test patient above to inspect available End-Diastole slices.
          </p>
        ) : selectedPatient.slices.length === 0 ? (
          <p className="text-xs text-ink-secondary">
            No slices available for {selectedPatient.patient_id}.
          </p>
        ) : (
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-ink-secondary">
                ED Slice Index ({availableIndices.length} available)
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  aria-label="Previous slice"
                  disabled={!canStepPrev}
                  onClick={() => canStepPrev && onSelectSlice(availableIndices[currentPos - 1])}
                  className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-border-subtle bg-surface text-ink transition-colors hover:border-accent disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label="Next slice"
                  disabled={!canStepNext}
                  onClick={() => canStepNext && onSelectSlice(availableIndices[currentPos + 1])}
                  className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-border-subtle bg-surface text-ink transition-colors hover:border-accent disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5" role="group" aria-label="ED slice indices">
              {selectedPatient.slices.map((s) => {
                const active = s.slice_index === selectedSliceIndex;
                return (
                  <button
                    key={s.slice_index}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onSelectSlice(s.slice_index)}
                    title={
                      s.has_foreground
                        ? `Slice ${s.slice_index}: contains GT foreground labels [${s.foreground_labels.join(", ")}]`
                        : `Slice ${s.slice_index}: background-only GT mask`
                    }
                    className={`min-w-[36px] rounded-lg border px-2.5 py-1.5 font-mono text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                      active
                        ? "border-accent bg-accent-subtle text-accent"
                        : "border-border-subtle bg-surface-secondary/40 text-ink hover:border-accent/60"
                    }`}
                  >
                    {s.slice_index}
                    {!s.has_foreground && <span className="ml-0.5 text-[9px] text-ink-secondary">°</span>}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Active Slice Summary (Clean hairline-separated facts, zero inner box) */}
        {selectedPatient && selectedSliceMeta && (
          <div className="space-y-2 border-t border-border-subtle/70 pt-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-ink">
                {selectedPatient.patient_id} · Slice {selectedSliceMeta.slice_index}
              </span>
              <StatusBadge
                tone={
                  selectedSliceMeta.mask_available
                    ? selectedSliceMeta.has_foreground
                      ? "success"
                      : "neutral"
                    : "warning"
                }
              >
                {selectedSliceMeta.mask_available
                  ? selectedSliceMeta.has_foreground
                    ? "GT Foreground Present"
                    : "GT Background-Only"
                  : "No GT Mask"}
              </StatusBadge>
            </div>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-secondary">
              <span>
                Size: <span className="font-mono text-ink">{selectedSliceMeta.raw_slice_shape[0]}×{selectedSliceMeta.raw_slice_shape[1]}</span>
              </span>
              <span>
                Group: <span className="font-mono text-ink">{selectedPatient.pathology_group}</span>
              </span>
              <span>
                Spacing: <span className="font-mono text-ink">{selectedSliceMeta.voxel_spacing ? `${selectedSliceMeta.voxel_spacing.slice(0, 2).map((v) => v.toFixed(2)).join("×")} mm` : "Unavailable"}</span>
              </span>
              <span>
                Labels: <span className="font-mono text-ink">{selectedSliceMeta.foreground_labels.length > 0 ? selectedSliceMeta.foreground_labels.join(", ") : "BG only"}</span>
              </span>
            </div>

            {isLoadingPreview && (
              <p className="text-xs text-ink-secondary">Loading original slice pixel array…</p>
            )}

            {Boolean(previewError) && (
              <div className="flex items-center justify-between gap-2 rounded-lg bg-[var(--status-error-bg)] px-3 py-2 text-xs text-status-error">
                <span>Failed to load source slice image.</span>
                <button type="button" onClick={onRetryPreview} className="font-semibold underline">
                  Retry
                </button>
              </div>
            )}

            {slicePreview && (
              <div className="flex flex-wrap justify-between gap-2 text-[11px] font-mono text-ink-secondary">
                <span>
                  Raw {slicePreview.dtype} range: [{slicePreview.intensity_stats.min.toFixed(1)}, {slicePreview.intensity_stats.max.toFixed(1)}]
                </span>
                <span>
                  Mean ± SD: {slicePreview.intensity_stats.mean.toFixed(1)} ± {slicePreview.intensity_stats.std.toFixed(1)}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Quiet Upload-Scope Note */}
      <div className="flex items-start gap-2 border-t border-border-subtle/60 pt-3 text-[11px] leading-snug text-ink-secondary">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" />
        <span>
          Arbitrary external NIfTI/DICOM/PNG uploads are intentionally disabled; inference runs strictly on verified ACDC held-out test slices.
        </span>
      </div>
    </section>
  );
}
