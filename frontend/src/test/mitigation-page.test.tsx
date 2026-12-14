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
import type { ExperimentsResponse, Phase5HypothesisRecord, SegmentRequest } from "@/types/api";

/** Helper building a full 19-hypothesis Phase 5 payload (10 + 3 + 3 + 3) matching canonical schema. */
function makeHypothesis(
  overrides: Partial<Phase5HypothesisRecord> & { condition_id: string; family_id: string }
): Phase5HypothesisRecord {
  return {
    ...MOCK_EXPERIMENTS_OK.phase5!.families[0].hypotheses[0],
    ...overrides,
  };
}

const FULL_PHASE5_EXPERIMENTS: ExperimentsResponse = {
  ...MOCK_EXPERIMENTS_OK,
  phase4: null,
  phase5: {
    ...MOCK_EXPERIMENTS_OK.phase5!,
    total_primary_hypotheses: 19,
    locked_mitigation_hyperparameters: {
      clahe_clip_limit: 0.01,
      clahe_grid_size: [16, 16],
      clahe_re_standardize: true,
      median_filter_size: 3,
      median_re_standardize: false,
      morphology_min_area: { RV: 30, MYO: 50, LV: 30 },
      myo_max_hole_size: 16,
    },
    families: [
      {
        ...MOCK_EXPERIMENTS_OK.phase5!.families[0],
        hypothesis_count_m: 10,
        hypotheses: [
          makeHypothesis({
            family_id: "family_1_postproc_alone",
            condition_id: "clean_baseline",
            condition_family: "clean",
            severity: "none",
            mean_baseline_dice: 0.8958,
            mean_mitigated_dice: 0.898,
            mean_difference: 0.0022,
            paired_t_pvalue_raw: 0.3893,
            paired_t_pvalue_holm: 1.0,
            significance_decision: "Not Significant",
          }),
          ...[
            "gaussian_noise_mild",
            "gaussian_noise_moderate",
            "gaussian_noise_severe",
            "gaussian_blur_mild",
            "gaussian_blur_moderate",
          ].map((cid) =>
            makeHypothesis({
              family_id: "family_1_postproc_alone",
              condition_id: cid,
              condition_family: cid.startsWith("gaussian_noise") ? "gaussian_noise" : "gaussian_blur",
              severity: cid.split("_").pop() ?? "mild",
              mean_difference: 0.0025,
              paired_t_pvalue_raw: 0.35,
              paired_t_pvalue_holm: 1.0,
              significance_decision: "Not Significant",
            })
          ),
          makeHypothesis({
            family_id: "family_1_postproc_alone",
            condition_id: "gaussian_blur_severe",
            condition_family: "gaussian_blur",
            severity: "severe",
            mean_baseline_dice: 0.7775,
            mean_mitigated_dice: 0.7915,
            mean_difference: 0.014,
            paired_t_pvalue_raw: 0.059421,
            paired_t_pvalue_holm: 0.59421,
            significance_decision: "Nominal Only (Unadjusted)",
          }),
          ...[
            "contrast_reduction_mild",
            "contrast_reduction_moderate",
            "contrast_reduction_severe",
          ].map((cid) =>
            makeHypothesis({
              family_id: "family_1_postproc_alone",
              condition_id: cid,
              condition_family: "contrast_reduction",
              severity: cid.split("_").pop() ?? "mild",
              mean_difference: cid.endsWith("severe") ? -0.0002 : 0.0014,
              paired_t_pvalue_raw: 0.55,
              paired_t_pvalue_holm: 1.0,
              significance_decision: "Not Significant",
            })
          ),
        ],
      },
      {
        ...MOCK_EXPERIMENTS_OK.phase5!.families[1],
        hypothesis_count_m: 3,
        hypotheses: [
          makeHypothesis({
            family_id: "family_2_clahe_alone",
            family_name: "Family 2 (CLAHE, m=3)",
            condition_id: "contrast_reduction_mild",
            condition_family: "contrast_reduction",
            severity: "mild",
            intervention_arm: "CLAHE Alone (clip=0.01)",
            mean_baseline_dice: 0.8956,
            mean_mitigated_dice: 0.8896,
            mean_difference: -0.006,
            paired_t_pvalue_raw: 0.0622,
            paired_t_pvalue_holm: 0.1245,
            significance_decision: "Not Significant",
          }),
          makeHypothesis({
            family_id: "family_2_clahe_alone",
            family_name: "Family 2 (CLAHE, m=3)",
            condition_id: "contrast_reduction_moderate",
            condition_family: "contrast_reduction",
            severity: "moderate",
            intervention_arm: "CLAHE Alone (clip=0.01)",
            mean_baseline_dice: 0.8935,
            mean_mitigated_dice: 0.8896,
            mean_difference: -0.0039,
            paired_t_pvalue_raw: 0.3281,
            paired_t_pvalue_holm: 0.3281,
            significance_decision: "Not Significant",
          }),
          MOCK_EXPERIMENTS_OK.phase5!.families[1].hypotheses[0],
        ],
      },
      {
        ...MOCK_EXPERIMENTS_OK.phase5!.families[2],
        hypothesis_count_m: 3,
        hypotheses: [
          makeHypothesis({
            family_id: "family_3_clahe_plus_postproc",
            family_name: "Family 3 (Combined Contrast, m=3)",
            condition_id: "contrast_reduction_mild",
            condition_family: "contrast_reduction",
            severity: "mild",
            intervention_arm: "Combined (CLAHE + Post-Processing)",
            mean_baseline_dice: 0.8956,
            mean_mitigated_dice: 0.8921,
            mean_difference: -0.0035,
            paired_t_pvalue_raw: 0.2112,
            paired_t_pvalue_holm: 0.4224,
            significance_decision: "Not Significant",
          }),
          makeHypothesis({
            family_id: "family_3_clahe_plus_postproc",
            family_name: "Family 3 (Combined Contrast, m=3)",
            condition_id: "contrast_reduction_moderate",
            condition_family: "contrast_reduction",
            severity: "moderate",
            intervention_arm: "Combined (CLAHE + Post-Processing)",
            mean_baseline_dice: 0.8935,
            mean_mitigated_dice: 0.8921,
            mean_difference: -0.0014,
            paired_t_pvalue_raw: 0.6233,
            paired_t_pvalue_holm: 0.6233,
            significance_decision: "Not Significant",
          }),
          MOCK_EXPERIMENTS_OK.phase5!.families[2].hypotheses[0],
        ],
      },
      {
        ...MOCK_EXPERIMENTS_OK.phase5!.families[3],
        hypothesis_count_m: 3,
        hypotheses: [
          MOCK_EXPERIMENTS_OK.phase5!.families[3].hypotheses[0],
          makeHypothesis({
            family_id: "family_4_median_plus_postproc",
            family_name: "Family 4 (Combined Noise, m=3)",
            condition_id: "gaussian_noise_moderate",
            condition_family: "gaussian_noise",
            severity: "moderate",
            intervention_arm: "Combined (Median + Post-Processing)",
            mean_baseline_dice: 0.8948,
            mean_mitigated_dice: 0.8922,
            mean_difference: -0.0026,
            paired_t_pvalue_raw: 0.5438,
            paired_t_pvalue_holm: 1.0,
            significance_decision: "Not Significant",
          }),
          makeHypothesis({
            family_id: "family_4_median_plus_postproc",
            family_name: "Family 4 (Combined Noise, m=3)",
            condition_id: "gaussian_noise_severe",
            condition_family: "gaussian_noise",
            severity: "severe",
            intervention_arm: "Combined (Median + Post-Processing)",
            mean_baseline_dice: 0.8913,
            mean_mitigated_dice: 0.891,
            mean_difference: -0.0003,
            paired_t_pvalue_raw: 0.95959,
            paired_t_pvalue_holm: 1.0,
            significance_decision: "Not Significant",
          }),
        ],
      },
    ],
    clahe_invariance_summary: {
      ...MOCK_EXPERIMENTS_OK.phase5!.clahe_invariance_summary,
      stage_E_vs_F_clahe_output: {
        max_absolute_difference: 0.0,
        mean_absolute_difference: 0.0,
        prediction_pixel_agreement_mean_pct: 100.0,
        scientific_interpretation: "CLAHE outputs E and F are identical.",
      },
    },
  },
};

function renderMitigationPage() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <MemoryRouter initialEntries={["/mitigation"]}>
          <AppRoutes />
        </MemoryRouter>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

describe("Phase 5 Mitigation Explorer (/mitigation)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthApi, "getHealth").mockResolvedValue(MOCK_HEALTH_OK);
    vi.spyOn(overviewApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW_OK);
    vi.spyOn(experimentsApi, "getExperiments").mockResolvedValue(FULL_PHASE5_EXPERIMENTS);
    vi.spyOn(patientsApi, "getTestPatients").mockResolvedValue(MOCK_PATIENTS_OK);
    vi.spyOn(patientsApi, "getSlicePreview").mockResolvedValue(MOCK_SLICE_PREVIEW_OK);
  });

  it("renders Sections A-I, switches across all 4 family-specific pipelines, preserves CLAHE forensics, and exposes all 19 hypotheses in collapsible groups", async () => {
    const user = userEvent.setup();
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockImplementation(
      async (req: SegmentRequest) => {
        const isClahe = Boolean(req.mitigation?.clahe);
        const isMedian = Boolean(req.mitigation?.median);
        const isMorph = Boolean(req.mitigation?.morphology);
        const stages = [...MOCK_SEGMENT_RESPONSE_OK.preprocessing_stages];
        if (isClahe || isMedian) {
          stages.push({
            ...stages[0],
            stage_id: "restored_model_input",
            title: isClahe ? "Restoration Filter (CLAHE)" : "Restoration Filter (Median 3×3)",
          });
        }
        return {
          ...MOCK_SEGMENT_RESPONSE_OK,
          metadata: {
            ...MOCK_SEGMENT_RESPONSE_OK.metadata,
            patient_id: req.patient_id,
            slice_index: req.slice_index,
            applied_corruption: {
              family: req.corruption?.type ?? "clean",
              severity: String(req.corruption?.severity ?? "none"),
              parameter_value: 0.25,
              units: "none",
              seed: null,
            },
            applied_mitigation: {
              preprocessing_mode: isClahe ? "clahe" : isMedian ? "median" : "none",
              clahe: isClahe,
              median: isMedian,
              morphology: isMorph,
              parameters: {},
            },
          },
          preprocessing_stages: stages,
          metrics: MOCK_SEGMENT_RESPONSE_OK.metrics
            ? {
                ...MOCK_SEGMENT_RESPONSE_OK.metrics,
                mean_dice_foreground: isMedian
                  ? 0.8812
                  : isClahe && isMorph
                  ? 0.8921
                  : isClahe
                  ? 0.8896
                  : isMorph
                  ? 0.7999
                  : 0.7775,
              }
            : null,
        };
      }
    );

    renderMitigationPage();

    // Section A heading & preprocessing vs post-processing explanation
    expect(
      await screen.findByRole("heading", { name: "Segmentation Recovery & Mitigation" })
    ).toBeInTheDocument();

    // Section B: All 4 families rendered
    expect(screen.getByRole("radio", { name: /Morphological Post-processing/i })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Preprocessing · 3 hypotheses/i })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /CLAHE \+ Post-processing/i })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Median Filtering \+ Post-processing/i })).toBeInTheDocument();

    // Default CLAHE sequence renders 4 stages + live score
    expect(await screen.findByText("CLAHE-Processed MRI")).toBeInTheDocument();
    expect(await screen.findAllByText(/0\.8896/)).toBeTruthy();

    // Test zoom / reset / opacity / difference tab
    await user.click(screen.getByRole("tab", { name: "Difference vs. Reference GT" }));
    expect(screen.getByText("Unmitigated Baseline vs. Reference GT")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /Pipeline Sequence/i }));
    await user.click(screen.getByRole("button", { name: "Zoom in" }));
    expect(screen.getByText("125%")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Reset/i }));
    expect(screen.getByText("100%")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Overlay opacity"), { target: { value: "45" } });
    expect(screen.getByText("45%")).toBeInTheDocument();

    // Switch to Family 1: Morphological Post-processing -> renders raw vs refined comparison without preprocessed stage
    await user.click(screen.getByRole("radio", { name: /Morphological Post-processing/i }));
    expect(await screen.findByText("Original Raw Model Prediction")).toBeInTheDocument();
    expect(screen.getByText("Refined Mask (LCC + Hole Fill)")).toBeInTheDocument();

    // Switch to Family 4: Median + Post-processing -> renders Median-Filtered MRI & Refined Prediction
    await user.click(screen.getByRole("radio", { name: /Median Filtering \+ Post-processing/i }));
    expect(await screen.findByText("Median-Filtered MRI (3×3)")).toBeInTheDocument();
    expect(screen.getByText("Refined Prediction")).toBeInTheDocument();

    // Section F: Standalone CLAHE Forensic Investigation & Stage Equivalence Disclosure
    expect(
      screen.getByRole("heading", { name: "Investigating the Apparent CLAHE Improvement" })
    ).toBeInTheDocument();
    expect(screen.getAllByText(/\+0\.0738/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/\+0\.0800/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/-0\.0062/).length).toBeGreaterThanOrEqual(1);
    await user.click(
      screen.getByRole("button", { name: /Technical Forensic Audit & Stage Equivalence Evidence/i })
    );
    expect(screen.getByText("2.384185791015625e-7")).toBeInTheDocument();

    // Section G: Detailed Experiment Explorer is COLLAPSED by default, expands to show all 4 groups (19 hypotheses)
    expect(screen.queryByRole("columnheader", { name: "Hypothesis / Condition" })).not.toBeInTheDocument();
    await user.click(
      screen.getByRole("button", { name: /Detailed Experiment Explorer \(19 Canonical Hypotheses\)/i })
    );
    expect(screen.getByRole("columnheader", { name: "Hypothesis / Condition" })).toBeInTheDocument();
    // Group 1 (10 hypotheses) is expanded; expand Groups 2, 3, and 4 so all 19 hypotheses render
    await user.click(screen.getByRole("button", { name: /CLAHE.*Family 2/i }));
    await user.click(screen.getByRole("button", { name: /CLAHE \+ Post-processing.*Family 3/i }));
    await user.click(screen.getByRole("button", { name: /Median Filtering \+ Post-processing.*Family 4/i }));
    expect(screen.getAllByRole("row").length).toBeGreaterThanOrEqual(23); // 4 headers + 19 hypotheses = 23 rows

    // Section H & I expandable checks
    await user.click(
      screen.getByRole("button", { name: /Statistical Evidence & Family-Local Holm Methodology/i })
    );
    expect(
      screen.getByText(/Four Family-Local Holm Correction Groups \(Not Global m=19\)/i)
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Methodology & Limitations/i }));
    expect(
      screen.getByText(/clip_limit = 0\.01 · tile_grid_size = \(16, 16\)/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText("These experiments do not establish clinical or diagnostic validation.")
    ).toBeInTheDocument();
  });

  it("handles missing Ground Truth safely and flags unavailable restored_model_input without fabricating", async () => {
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
    // Response omits restored_model_input AND ground truth
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue({
      ...MOCK_SEGMENT_RESPONSE_OK,
      metadata: {
        ...MOCK_SEGMENT_RESPONSE_OK.metadata,
        patient_id: "patient038",
        slice_index: 5,
        applied_corruption: {
          family: "contrast_reduction",
          severity: "severe",
          parameter_value: 0.25,
          units: "scaling factor alpha",
          seed: null,
        },
        applied_mitigation: {
          preprocessing_mode: "clahe",
          clahe: true,
          median: false,
          morphology: false,
          parameters: {},
        },
      },
      ground_truth_available: false,
      ground_truth_model_space_mask: null,
      raw_metrics: null,
      metrics: null,
    });

    renderMitigationPage();
    await user.selectOptions(await screen.findByLabelText("ACDC Test Patient"), "patient038");

    expect(
      await screen.findByText(/Ground truth unavailable for this slice/i)
    ).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Difference vs. Reference GT" })).toBeDisabled();
    expect(screen.getByText(/restored_model_input/i)).toBeInTheDocument();
  });

  it("recovers cleanly from Phase 5 API error via Retry", async () => {
    const user = userEvent.setup();
    const err = new ApiClientError("Phase 5 backend unreachable", "network_unreachable", null);
    const spy = vi
      .spyOn(experimentsApi, "getExperiments")
      .mockRejectedValueOnce(err)
      .mockResolvedValueOnce(FULL_PHASE5_EXPERIMENTS);
    vi.spyOn(inferenceApi, "executeSegmentationInference").mockResolvedValue(MOCK_SEGMENT_RESPONSE_OK);

    renderMitigationPage();
    expect(
      await screen.findByText("Unable to load Phase 5 mitigation experiment artifacts")
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Retry/i }));
    expect(spy).toHaveBeenCalledTimes(2);
    expect(
      await screen.findByRole("heading", { name: "Segmentation Recovery & Mitigation" })
    ).toBeInTheDocument();
  });
});
