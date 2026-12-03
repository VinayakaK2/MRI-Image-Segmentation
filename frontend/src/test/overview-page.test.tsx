import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/app/App";
import { ApiClientError } from "@/services/api/client";
import * as experimentsApi from "@/services/api/experiments";
import * as healthApi from "@/services/api/health";
import * as inferenceApi from "@/services/api/inference";
import * as overviewApi from "@/services/api/overview";
import {
  MOCK_EXPERIMENTS_OK,
  MOCK_HEALTH_OK,
  MOCK_OVERVIEW_OK,
  MOCK_SEGMENT_RESPONSE_OK,
} from "@/test/fixtures";
import { ThemeProvider } from "@/theme/theme-context";

function renderOverview() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MemoryRouter initialEntries={["/overview"]}>
          <AppRoutes />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

describe("Doctor-First Research Overview (/overview)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the 7-section doctor-first narrative, real ACDC visuals, separated aggregations, and Level-3 disclosures", async () => {
    const user = userEvent.setup();
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW_OK);
    vi.spyOn(experimentsApi, "getExperiments").mockResolvedValue(MOCK_EXPERIMENTS_OK);
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue({
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: {
        ...MOCK_SEGMENT_RESPONSE_OK.metadata,
        patient_id: "patient004",
        slice_index: 5,
      },
    });

    renderOverview();

    // Section 1: Research Introduction + Level-3 technical details
    expect(await screen.findByText(/Research Context & Objective/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Technical Model, Checkpoint & Cohort Details/i }));
    expect(screen.getByText("1,963,860")).toBeInTheDocument();

    // Section 2: Prominent Key Research Findings + CLAHE confound
    expect(screen.getByRole("heading", { name: "Key Research Findings" })).toBeInTheDocument();
    expect(screen.getByText(/Relative Stability Under Tested Gaussian Noise/i)).toBeInTheDocument();
    expect(screen.getByText(/High Sensitivity to Image Blurring/i)).toBeInTheDocument();
    expect(screen.getByText(/Sensitivity to Severe Contrast Reduction/i)).toBeInTheDocument();
    expect(screen.getByText(/Mitigation Did Not Establish Reliable Recovery/i)).toBeInTheDocument();

    // Section 3: Actual ACDC MRI, Reference GT, and Model Prediction
    expect(await screen.findByText("Original Cardiac MRI")).toBeInTheDocument();
    expect(screen.getByText("Reference Ground Truth")).toBeInTheDocument();
    expect(screen.getByText("Model-Predicted Segmentation")).toBeInTheDocument();

    // Section 4: Separated Clean-Test Baseline + Level-3 breakdown
    expect(screen.getByText("0.8958")).toBeInTheDocument();
    expect(screen.getByText("0.8161")).toBeInTheDocument();
    expect(screen.getByText("0.8297")).toBeInTheDocument();
    expect(screen.getByText("0.7617")).toBeInTheDocument();
    expect(screen.getAllByText(/Patient-level pooled Dice \(n=15\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/130 slices had at least one annotated foreground pixel/i)).toBeInTheDocument();
    expect(screen.getAllByText(/clinical diagnostic accuracy/i).length).toBeGreaterThanOrEqual(1);

    // Section 5: Image-Quality Robustness + zero-based chart + Level-3 Phase 4 table
    expect(screen.getByText("Largest Degradation")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Slice-level (n=131)" }));
    expect(screen.getByText(/Slice-level unweighted mean \(n=131 nested slices\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Inspect Complete Phase 4 Statistical Table/i }));
    expect(screen.getByText("Gaussian Blur (Sev, sigma=2.50)")).toBeInTheDocument();

    // Section 6: Phase 5 Mitigation & Normalization Audit + CLAHE causal breakdown + Level-3 Phase 5 table
    expect(
      screen.getByText(/Critical Forensic Finding: Apparent CLAHE Recovery Was Explained by Normalization Behaviour/i)
    ).toBeInTheDocument();
    expect(screen.getByText("Dice 0.8158")).toBeInTheDocument();
    expect(screen.getAllByText("+0.0738").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("+0.0800")).toBeInTheDocument();
    expect(screen.getAllByText("-0.0062").length).toBeGreaterThanOrEqual(1);
    await user.click(screen.getByRole("button", { name: /Inspect All 19 Phase 5 Hypotheses/i }));
    expect(screen.getAllByText("contrast_reduction_severe").length).toBeGreaterThanOrEqual(2);

    // Section 7: Final Research Conclusion & Explicit Limitations
    expect(screen.getByText("What This Study Established")).toBeInTheDocument();
    expect(screen.getByText(/What This Study Did NOT Establish \(Limitations\)/i)).toBeInTheDocument();

    // 7-section sticky navigation
    const sectionNav = screen.getByRole("navigation", { name: "Overview section navigation" });
    expect(sectionNav).toHaveTextContent("1. Introduction");
    expect(sectionNav).toHaveTextContent("7. Conclusions & Limits");
  });

  it("displays 'Not verified' across baseline scores when checkpoint integrity fails", async () => {
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue({
      ...MOCK_OVERVIEW_OK,
      checkpoints: [
        {
          ...MOCK_OVERVIEW_OK.checkpoints[0],
          integrity_verified: false,
          verified_sha256: null,
        },
      ],
    });
    vi.spyOn(experimentsApi, "getExperiments").mockResolvedValue(MOCK_EXPERIMENTS_OK);
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue(MOCK_SEGMENT_RESPONSE_OK);

    renderOverview();

    expect((await screen.findAllByText("Not verified")).length).toBeGreaterThanOrEqual(4);
    expect(screen.queryByText("0.8958")).not.toBeInTheDocument();
  });

  it("renders informative error state with retry action when backend is unreachable", async () => {
    const user = userEvent.setup();
    const err = new ApiClientError(
      "Unable to connect to the local FastAPI backend",
      "network_unreachable",
      null,
      "BACKEND_UNREACHABLE"
    );
    const healthSpy = vi.spyOn(healthApi, "getHealth").mockRejectedValue(err);
    const overviewSpy = vi.spyOn(overviewApi, "getOverview").mockRejectedValue(err);
    const expSpy = vi.spyOn(experimentsApi, "getExperiments").mockRejectedValue(err);

    renderOverview();

    expect(await screen.findByText("Unable to load backend overview metadata")).toBeInTheDocument();
    expect(screen.getByText("Disconnected")).toBeInTheDocument();

    const retryButtons = screen.getAllByRole("button", { name: /Retry/i });
    await user.click(retryButtons[0]);
    expect(healthSpy).toHaveBeenCalledTimes(2);
    expect(overviewSpy).toHaveBeenCalledTimes(2);
    expect(expSpy).toHaveBeenCalledTimes(2);
  });

  it("renders explicit empty states when Phase 4 and Phase 5 artifacts are unavailable", async () => {
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW_OK);
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue(MOCK_SEGMENT_RESPONSE_OK);
    vi.spyOn(experimentsApi, "getExperiments").mockResolvedValue({
      phase_filter: null,
      family_filter: null,
      patient_id_filter: null,
      phase4: {
        available: false,
        error: "Phase 4 missing",
        experiment_id: null,
        checkpoint_sha256: null,
        total_test_slices: null,
        n_patients: null,
        conditions: [],
      },
      phase5: {
        available: false,
        error: "Phase 5 missing",
        experiment_id: null,
        checkpoint_sha256: null,
        total_primary_hypotheses: 0,
        locked_mitigation_hyperparameters: {},
        statistical_protocol: {},
        families: [],
        arm_metrics: [],
        negative_controls: [],
        clahe_invariance_summary: null,
      },
    });

    renderOverview();

    expect(await screen.findByText("Key research findings cannot be verified")).toBeInTheDocument();
    expect(screen.getByText("Phase 4 robustness artifacts unavailable")).toBeInTheDocument();
    expect(screen.getByText("Phase 5 mitigation artifacts unavailable")).toBeInTheDocument();
  });
});
