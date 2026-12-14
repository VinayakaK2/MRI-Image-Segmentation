import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/app/App";
import * as healthApi from "@/services/api/health";
import * as inferenceApi from "@/services/api/inference";
import * as overviewApi from "@/services/api/overview";
import * as patientsApi from "@/services/api/patients";
import {
  MOCK_HEALTH_OK,
  MOCK_OVERVIEW_OK,
  MOCK_PATIENTS_OK,
  MOCK_SEGMENT_RESPONSE_OK,
  MOCK_SLICE_PREVIEW_OK,
} from "@/test/fixtures";
import { ThemeProvider } from "@/theme/theme-context";
import { computeForegroundDiffCounts, DEFAULT_CLASS_VISIBILITY } from "@/utils/mask-canvas";

function renderSegmentationWorkspace() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MemoryRouter initialEntries={["/segmentation"]}>
          <AppRoutes />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

describe("Segmentation Workspace (/segmentation)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW_OK);
    vi.spyOn(patientsApi, "getTestPatients").mockResolvedValue(MOCK_PATIENTS_OK);
    vi.spyOn(patientsApi, "getSlicePreview").mockResolvedValue(MOCK_SLICE_PREVIEW_OK);
  });

  it("loads ACDC test cohort, executes synchronous inference with exact payload, and separates raw vs post-processed stages", async () => {
    const user = userEvent.setup();
    const blurredMock = {
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: {
        ...MOCK_SEGMENT_RESPONSE_OK.metadata,
        applied_corruption: {
          family: "gaussian_blur",
          severity: "severe",
          parameter_value: 2.5,
          units: "pixels",
          seed: null,
        },
      },
    };
    const inferSpy = vi
      .spyOn(inferenceApi, "executeSegmentationInference")
      .mockResolvedValueOnce(blurredMock)
      .mockResolvedValueOnce(MOCK_SEGMENT_RESPONSE_OK);

    renderSegmentationWorkspace();

    // Auto-selects patient001 foreground slice 4 and loads real source preview
    expect((await screen.findAllByText("patient001 · Slice 4")).length).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText(/Raw float32 range:/i)).toBeInTheDocument();
    expect(screen.getByText(/Arbitrary external NIfTI\/DICOM\/PNG uploads are intentionally disabled/i)).toBeInTheDocument();

    // Configure Gaussian Blur Severe + Morphology and run synchronous inference
    await user.selectOptions(screen.getByLabelText("Controlled Image-Quality Condition"), "gaussian_blur");
    await user.click(screen.getByRole("button", { name: /Severe \(σ = 2\.50 px\)/i }));
    await user.click(screen.getByLabelText(/Morphological Post-Processing/i));
    await user.click(screen.getByRole("button", { name: /Run Segmentation/i }));

    expect(inferSpy).toHaveBeenCalledTimes(1);
    expect(inferSpy.mock.calls[0][0]).toEqual({
      patient_id: "patient001",
      slice_index: 4,
      checkpoint_id: "canonical_50epoch",
      corruption: { type: "gaussian_blur", severity: "severe" },
      mitigation: { clahe: false, median: false, morphology: true },
    });

    // Pipeline, quality comparison, metrics, and preprocessing stages appear
    expect(await screen.findByText("5-Stage Segmentation Pipeline")).toBeInTheDocument();
    expect(screen.getByText("4. Per-Slice Z-Score Model Tensor")).toBeInTheDocument();
    expect(screen.getByText("Image-Quality Variation Context")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Compare With Clean Baseline/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Raw Argmax" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Post-Processed" })).toBeInTheDocument();
    expect(screen.getByText("0.9102")).toBeInTheDocument();

    // Expandable technical telemetry reveals float32 intensity stats and geometry bounds
    await user.click(
      screen.getByRole("button", {
        name: /Technical Telemetry \(Float32 Tensor Stats, Geometry Bounds & Display Mapping\)/i,
      })
    );
    expect(screen.getByText(/Geometry Record:/i)).toBeInTheDocument();

    // Opt-in side-by-side clean comparison calls backend once with clean condition
    await user.click(screen.getByRole("button", { name: /Compare With Clean Baseline/i }));
    expect(inferSpy).toHaveBeenCalledTimes(2);
    expect(inferSpy.mock.calls[1][0].corruption).toEqual({ type: "clean" });
    expect(await screen.findByText("Clean Input + Prediction")).toBeInTheDocument();

    // Zoom, Reset, Class toggles, Opacity slider
    await user.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(screen.getByText("125%")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reset view" }));
    expect(screen.getByText("100%")).toBeInTheDocument();

    const rvToggle = screen.getByRole("button", { name: /1: RV/i });
    expect(rvToggle).toHaveAttribute("aria-pressed", "true");
    await user.click(rvToggle);
    expect(rvToggle).toHaveAttribute("aria-pressed", "false");

    const opacitySlider = screen.getByLabelText("Overlay opacity");
    fireEvent.change(opacitySlider, { target: { value: "45" } });
    expect(screen.getByText("45%")).toBeInTheDocument();
  });

  it("invalidates previous results on slice change and prevents stale responses from overwriting", async () => {
    const user = userEvent.setup();
    let resolveDelayed!: (value: typeof MOCK_SEGMENT_RESPONSE_OK) => void;
    const delayedPromise = new Promise<typeof MOCK_SEGMENT_RESPONSE_OK>((resolve) => {
      resolveDelayed = resolve;
    });
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockReturnValue(delayedPromise);

    renderSegmentationWorkspace();
    expect((await screen.findAllByText("patient001 · Slice 4")).length).toBeGreaterThanOrEqual(1);

    // Start inference on slice 4
    await user.click(screen.getByRole("button", { name: /Run Segmentation/i }));
    expect(screen.getByText(/Submitting synchronous inference request/i)).toBeInTheDocument();

    // Change slice to 0 while request is in flight
    await user.click(screen.getByRole("button", { name: /^0/ }));
    expect((await screen.findAllByText("patient001 · Slice 0")).length).toBeGreaterThanOrEqual(1);

    // Resolve old slice 4 response — must NOT overwrite slice 0 state
    resolveDelayed(MOCK_SEGMENT_RESPONSE_OK);
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByText("5-Stage Segmentation Pipeline")).not.toBeInTheDocument();
  });

  it("disables GT views and displays explicit missing-GT notice without fake metrics", async () => {
    const user = userEvent.setup();
    vi.spyOn(patientsApi, "getSlicePreview").mockResolvedValue({
      ...MOCK_PATIENTS_OK,
      selected_slice_preview: {
        ...MOCK_SLICE_PREVIEW_OK.selected_slice_preview!,
        patient_id: "patient038",
        slice_index: 5,
        height: 276,
        width: 384,
        ground_truth_available: false,
        ground_truth_display_space_mask: null,
      },
    });
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue({
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: { ...MOCK_SEGMENT_RESPONSE_OK.metadata, patient_id: "patient038", slice_index: 5 },
      geometry: {
        ...MOCK_SEGMENT_RESPONSE_OK.geometry,
        original_height: 276,
        original_width: 384,
        was_padded: false,
        was_cropped: true,
        cropped_regions_unrecoverable: true,
        crop_bounds: { row_start: 10, row_end: 266, col_start: 64, col_end: 320 },
      },
      input_preview_display_space: {
        ...MOCK_SEGMENT_RESPONSE_OK.input_preview_display_space,
        height: 276,
        width: 384,
      },
      raw_display_space_mask: {
        ...MOCK_SEGMENT_RESPONSE_OK.raw_display_space_mask,
        height: 276,
        width: 384,
      },
      display_space_mask: {
        ...MOCK_SEGMENT_RESPONSE_OK.display_space_mask,
        height: 276,
        width: 384,
      },
      display_space_overlay: {
        ...MOCK_SEGMENT_RESPONSE_OK.display_space_overlay,
        height: 276,
        width: 384,
      },
      ground_truth_available: false,
      ground_truth_model_space_mask: null,
      raw_metrics: null,
      metrics: null,
    });

    renderSegmentationWorkspace();
    await user.selectOptions(await screen.findByLabelText("ACDC Test Patient"), "patient038");
    await user.click(screen.getByRole("button", { name: /Run Segmentation/i }));

    expect(
      await screen.findByText("Ground truth unavailable — segmentation quality metrics cannot be calculated.")
    ).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Pred vs GT" })).toBeDisabled();
    expect(screen.getByRole("tab", { name: "Difference View" })).toBeDisabled();
    expect(screen.getByText(/center-cropped for inference/i)).toBeInTheDocument();
  });

  it("computes pixel-aligned difference counts accurately and rejects mismatched mask geometry", () => {
    const counts = computeForegroundDiffCounts(
      { width: 2, height: 2, labels: new Uint8Array([0, 1, 2, 1]) },
      { width: 2, height: 2, labels: new Uint8Array([0, 1, 3, 0]) },
      DEFAULT_CLASS_VISIBILITY
    );
    expect(counts).toEqual({
      truePositivePixels: 1,
      falsePositivePixels: 2,
      falseNegativePixels: 1,
    });

    expect(() =>
      computeForegroundDiffCounts(
        { width: 2, height: 2, labels: new Uint8Array(4) },
        { width: 3, height: 2, labels: new Uint8Array(6) },
        DEFAULT_CLASS_VISIBILITY
      )
    ).toThrow(/identical spatial dimensions/i);
  });
});
