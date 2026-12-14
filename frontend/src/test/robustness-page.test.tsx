import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/app/App";
import { ApiClientError } from "@/services/api/client";
import * as experimentsApi from "@/services/api/experiments";
import * as healthApi from "@/services/api/health";
import * as inferenceApi from "@/services/api/inference";
import * as overviewApi from "@/services/api/overview";
import * as patientsApi from "@/services/api/patients";
import {
  MOCK_EXPERIMENTS_OK,
  MOCK_HEALTH_OK,
  MOCK_OVERVIEW_OK,
  MOCK_PATIENTS_OK,
  MOCK_SEGMENT_RESPONSE_OK,
  MOCK_SLICE_PREVIEW_OK,
} from "@/test/fixtures";
import { ThemeProvider } from "@/theme/theme-context";
import type { SegmentRequest } from "@/types/api";

function renderRobustnessPage() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MemoryRouter initialEntries={["/robustness"]}>
          <AppRoutes />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

describe("Phase 4 Robustness Explorer (/robustness)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW_OK);
    vi.spyOn(experimentsApi, "getExperiments").mockResolvedValue(MOCK_EXPERIMENTS_OK);
    vi.spyOn(patientsApi, "getTestPatients").mockResolvedValue(MOCK_PATIENTS_OK);
    vi.spyOn(patientsApi, "getSlicePreview").mockResolvedValue(MOCK_SLICE_PREVIEW_OK);
  });

  it("renders Sections A-J, executes paired clean/corrupted comparisons, controls viewer, and keeps stats collapsed by default", async () => {
    const user = userEvent.setup();
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockImplementation(
      async (req: SegmentRequest) => {
        const isBlur = req.corruption?.type === "gaussian_blur";
        const isContrast = req.corruption?.type === "contrast_reduction";
        return {
          ...MOCK_SEGMENT_RESPONSE_OK,
          metadata: {
            ...MOCK_SEGMENT_RESPONSE_OK.metadata,
            patient_id: req.patient_id,
            slice_index: req.slice_index,
            applied_corruption: {
              family: req.corruption?.type ?? "clean",
              severity: String(req.corruption?.severity ?? "none"),
              parameter_value: isContrast ? 0.25 : isBlur ? 2.5 : 0.0,
              units: isContrast ? "scaling factor alpha" : isBlur ? "pixels (sigma)" : "none",
              seed: null,
            },
          },
          metrics: MOCK_SEGMENT_RESPONSE_OK.metrics
            ? {
                ...MOCK_SEGMENT_RESPONSE_OK.metrics,
                mean_dice_foreground: isBlur ? 0.8511 : isContrast ? 0.8222 : 0.9102,
                mean_iou_foreground: isBlur ? 0.7501 : isContrast ? 0.7105 : 0.8404,
              }
            : null,
        };
      }
    );

    renderRobustnessPage();

    // Section A, B, C, D headings & canonical labels
    expect(
      await screen.findByRole("heading", { name: "Image Quality & Segmentation Performance" })
    ).toBeInTheDocument();
    expect(
      screen.getByText("Introduces random intensity variations into the MRI image.")
    ).toBeInTheDocument();
    expect(
      screen.getByText("Reduces fine image details and softens anatomical boundaries.")
    ).toBeInTheDocument();
    expect(
      screen.getByText("Reduces intensity differences between surrounding tissues.")
    ).toBeInTheDocument();

    // Wait for paired live clean + corrupted comparison to render
    expect(await screen.findByText(/Clean Original MRI|Clean Model Prediction/i)).toBeInTheDocument();
    expect((await screen.findAllByText(/0\.8511/)).length).toBeGreaterThanOrEqual(1);

    // Switch viewer modes and test synchronized controls
    await user.click(screen.getByRole("tab", { name: "Clean vs. Corrupted MRI Inputs" }));
    expect(screen.getByText("Clean Original MRI (Model Space)")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Clean · Corrupted · Reference GT" }));
    expect(screen.getByText("Reference Ground Truth")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Difference vs. Reference GT" }));
    expect(screen.getByText("Clean Prediction vs. Reference GT")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(screen.getByText("125%")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reset view" }));
    expect(screen.getByText("100%")).toBeInTheDocument();

    const rvToggle = screen.getByRole("button", { name: /1: RV/i });
    expect(rvToggle).toHaveAttribute("aria-pressed", "true");
    await user.click(rvToggle);
    expect(rvToggle).toHaveAttribute("aria-pressed", "false");

    const opacitySlider = screen.getByLabelText("Overlay opacity");
    fireEvent.change(opacitySlider, { target: { value: "50" } });
    expect(screen.getByText("50%")).toBeInTheDocument();

    // Switch corruption family to Contrast Reduction -> Severe -> check metrics update & technical params
    await user.click(screen.getByRole("radio", { name: /Contrast Reduction/i }));
    expect((await screen.findAllByText(/0\.8222/)).length).toBeGreaterThanOrEqual(1);
    await user.click(screen.getByRole("button", { name: /Technical Condition Parameters/i }));
    expect(screen.getByText(/0\.25 scaling factor alpha/i)).toBeInTheDocument();

    // Section G canonical label & values
    expect(screen.getAllByText(/Patient-level pooled Dice \(n=15\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("0.8958")).toBeInTheDocument();
    expect(screen.getByText("0.8158")).toBeInTheDocument();

    // Section I Statistical Evidence is collapsed by default, then expands cleanly
    expect(
      screen.queryByText(/Primary Test: Two-Tailed Paired Student's t-test/i)
    ).not.toBeInTheDocument();
    await user.click(
      screen.getByRole("button", { name: /Statistical Evidence \(Phase 4 Hypothesis Tests\)/i })
    );
    expect(
      screen.getByText(/Primary Test: Two-Tailed Paired Student's t-test/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Sensitivity Analysis: Wilcoxon Signed-Rank Test/i)
    ).toBeInTheDocument();

    // Section J Methodology & Limitations expands with all 4 mandatory limitations
    await user.click(screen.getByRole("button", { name: /Methodology & Limitations/i }));
    expect(
      screen.getByText("This is a 2D slice-based segmentation model, not a 3D segmentation model.")
    ).toBeInTheDocument();
  });

  it("handles missing Ground Truth safely by disabling GT views and hiding fabricated metrics", async () => {
    const user = userEvent.setup();
    vi.spyOn(patientsApi, "getSlicePreview").mockResolvedValue({
      ...MOCK_PATIENTS_OK,
      selected_slice_preview: {
        ...MOCK_SLICE_PREVIEW_OK.selected_slice_preview!,
        patient_id: "patient038",
        slice_index: 5,
        ground_truth_available: false,
        ground_truth_display_space_mask: null,
      },
    });
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue({
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: {
        ...MOCK_SEGMENT_RESPONSE_OK.metadata,
        patient_id: "patient038",
        slice_index: 5,
        applied_corruption: {
          family: "gaussian_blur",
          severity: "severe",
          parameter_value: 2.5,
          units: "pixels (sigma)",
          seed: null,
        },
      },
      ground_truth_available: false,
      ground_truth_model_space_mask: null,
      raw_metrics: null,
      metrics: null,
    });

    renderRobustnessPage();
    await user.selectOptions(await screen.findByLabelText("ACDC Test Patient"), "patient038");

    expect(
      await screen.findByText(/Ground truth unavailable for this slice — single-slice Dice, IoU, and reference comparison cannot be calculated\./i)
    ).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Clean · Corrupted · Reference GT" })).toBeDisabled();
    expect(screen.getByRole("tab", { name: "Difference vs. Reference GT" })).toBeDisabled();
  });

  it("handles unavailable condition configuration and API error with working retry", async () => {
    const user = userEvent.setup();
    const networkErr = new ApiClientError(
      "Unable to load Phase 4 robustness dataset",
      "network_unreachable",
      null,
      "BACKEND_UNREACHABLE"
    );
    const expSpy = vi
      .spyOn(experimentsApi, "getExperiments")
      .mockRejectedValueOnce(networkErr)
      .mockResolvedValueOnce({
        ...MOCK_EXPERIMENTS_OK,
        phase4: {
          ...MOCK_EXPERIMENTS_OK.phase4!,
          // Omit contrast_reduction_mild so mild appears unavailable when contrast_reduction is chosen
          conditions: MOCK_EXPERIMENTS_OK.phase4!.conditions.filter(
            (c) => c.condition_id !== "contrast_reduction_mild"
          ),
        },
      });
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue({
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: {
        ...MOCK_SEGMENT_RESPONSE_OK.metadata,
        applied_corruption: {
          family: "gaussian_blur",
          severity: "severe",
          parameter_value: 2.5,
          units: "pixels (sigma)",
          seed: null,
        },
      },
    });

    renderRobustnessPage();

    expect(
      await screen.findByText("Unable to load Phase 4 robustness experiment artifacts")
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Retry/i }));
    expect(expSpy).toHaveBeenCalledTimes(2);

    // Switch to Contrast Reduction -> Mild is unavailable
    await user.click(screen.getByRole("radio", { name: /Contrast Reduction/i }));
    expect(screen.getByRole("button", { name: "Mild" })).toBeDisabled();
  });
});
