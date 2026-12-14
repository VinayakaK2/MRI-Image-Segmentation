import type { MitigationFamilyId } from "@/hooks/use-mitigation-comparison";
import type {
  Phase5ArmConditionMetrics,
  Phase5FamilyGroup,
  Phase5HypothesisRecord,
} from "@/types/api";

export interface MitigationFamilyUiMeta {
  familyId: MitigationFamilyId;
  shortTitle: string;
  fullName: string;
  stageKind: "Post-processing" | "Preprocessing" | "Combined Pipeline";
  purpose: string;
  outcomeSummary: string;
  outcomeTone: "neutral" | "warning" | "error";
  armKey: string;
  defaultConditionId: string;
  sequenceSteps: string[];
}

export const MITIGATION_FAMILY_ORDER: MitigationFamilyId[] = [
  "family_1_postproc_alone",
  "family_2_clahe_alone",
  "family_3_clahe_plus_postproc",
  "family_4_median_plus_postproc",
];

/** Canonical doctor-first descriptions & backend arm keys for the four Phase 5 families. */
export const MITIGATION_FAMILY_META: Record<MitigationFamilyId, MitigationFamilyUiMeta> = {
  family_1_postproc_alone: {
    familyId: "family_1_postproc_alone",
    shortTitle: "Morphological Post-processing",
    fullName: "Morphological Post-processing (LCC + Hole Fill)",
    stageKind: "Post-processing",
    purpose:
      "Refine predicted segmentation masks by handling small disconnected components, small holes, and region connectivity.",
    outcomeSummary:
      "0/10 Holm-significant improvements. Small positive shifts (+0.0140 in severe blur) did not establish statistically reliable recovery.",
    outcomeTone: "neutral",
    armKey: "postproc_alone",
    defaultConditionId: "gaussian_blur_severe",
    sequenceSteps: [
      "Degraded MRI Input",
      "Original Raw Prediction",
      "Refined Mask (LCC + Hole Fill)",
      "Reference Ground Truth",
    ],
  },
  family_2_clahe_alone: {
    familyId: "family_2_clahe_alone",
    shortTitle: "CLAHE",
    fullName: "Contrast Limited Adaptive Histogram Equalization (CLAHE)",
    stageKind: "Preprocessing",
    purpose: "Enhance local contrast in the input MRI image before segmentation.",
    outcomeSummary:
      "Apparent severe-contrast gain (+0.0738) was explained by Z-score normalization alone (+0.0800); independent CLAHE effect was −0.0062.",
    outcomeTone: "warning",
    armKey: "clahe_alone",
    defaultConditionId: "contrast_reduction_severe",
    sequenceSteps: [
      "Degraded MRI Input",
      "CLAHE-Processed MRI",
      "Model Prediction",
      "Reference Ground Truth",
    ],
  },
  family_3_clahe_plus_postproc: {
    familyId: "family_3_clahe_plus_postproc",
    shortTitle: "CLAHE + Post-processing",
    fullName: "CLAHE + Morphological Post-processing",
    stageKind: "Combined Pipeline",
    purpose:
      "Apply CLAHE to the input MRI, generate a model prediction, and then apply morphological refinement.",
    outcomeSummary:
      "Combined pipeline showed +0.0763 in severe contrast (Holm p = 2.55e-3), subject to the same normalization-attribution caveat.",
    outcomeTone: "warning",
    armKey: "combined_contrast",
    defaultConditionId: "contrast_reduction_severe",
    sequenceSteps: [
      "Degraded MRI Input",
      "CLAHE-Processed MRI",
      "Raw Model Prediction",
      "Refined Prediction",
      "Reference Ground Truth",
    ],
  },
  family_4_median_plus_postproc: {
    familyId: "family_4_median_plus_postproc",
    shortTitle: "Median Filtering + Post-processing",
    fullName: "Median Filtering (3×3) + Morphological Post-processing",
    stageKind: "Combined Pipeline",
    purpose: "Apply median filtering to the input MRI and then refine the resulting model segmentation.",
    outcomeSummary:
      "0/3 improvements established across noise severities (−0.0003 Dice change in severe noise, Holm p = 1.0000).",
    outcomeTone: "neutral",
    armKey: "combined_noise",
    defaultConditionId: "gaussian_noise_severe",
    sequenceSteps: [
      "Degraded MRI Input",
      "Median-Filtered MRI",
      "Raw Model Prediction",
      "Refined Prediction",
      "Reference Ground Truth",
    ],
  },
};

/** Formats a Phase 5 condition_id into readable doctor-first text. */
export function formatConditionDisplayName(conditionId: string): string {
  const labels: Record<string, string> = {
    clean_baseline: "Clean Baseline (No Degradation)",
    gaussian_noise_mild: "Gaussian Noise — Mild (std=0.02)",
    gaussian_noise_moderate: "Gaussian Noise — Moderate (std=0.05)",
    gaussian_noise_severe: "Gaussian Noise — Severe (std=0.10)",
    gaussian_blur_mild: "Gaussian Blur — Mild (σ=0.75 px)",
    gaussian_blur_moderate: "Gaussian Blur — Moderate (σ=1.50 px)",
    gaussian_blur_severe: "Gaussian Blur — Severe (σ=2.50 px)",
    contrast_reduction_mild: "Contrast Reduction — Mild (α=0.75)",
    contrast_reduction_moderate: "Contrast Reduction — Moderate (α=0.50)",
    contrast_reduction_severe: "Contrast Reduction — Severe (α=0.25)",
  };
  return labels[conditionId] ?? conditionId.replace(/_/g, " ");
}

/** Finds a matching arm_metrics entry cleanly without fabricating missing values. */
export function findArmConditionMetrics(
  armMetrics: Phase5ArmConditionMetrics[] | undefined,
  armKey: string,
  conditionId: string
): Phase5ArmConditionMetrics | null {
  if (!armMetrics || armMetrics.length === 0) {
    return null;
  }
  return (
    armMetrics.find(
      (entry) => entry.arm_key === armKey && entry.condition_id === conditionId
    ) ?? null
  );
}

/** Computes patient-level pooled foreground IoU delta when both baseline and mitigated arms exist. */
export function resolveCanonicalIouPair(
  armMetrics: Phase5ArmConditionMetrics[] | undefined,
  familyId: MitigationFamilyId,
  conditionId: string
): {
  baselineIou: number | null;
  mitigatedIou: number | null;
  iouDelta: number | null;
} {
  const armKey = MITIGATION_FAMILY_META[familyId].armKey;
  const unmitigated = findArmConditionMetrics(armMetrics, "unmitigated", conditionId);
  const mitigated = findArmConditionMetrics(armMetrics, armKey, conditionId);

  const baselineIou = unmitigated?.patient_summary?.mean_iou_foreground?.mean ?? null;
  const mitigatedIou = mitigated?.patient_summary?.mean_iou_foreground?.mean ?? null;
  const iouDelta =
    baselineIou !== null && mitigatedIou !== null ? mitigatedIou - baselineIou : null;

  return { baselineIou, mitigatedIou, iouDelta };
}

/** Chooses the default canonical hypothesis when switching mitigation families. */
export function pickDefaultHypothesis(
  family: Phase5FamilyGroup | undefined,
  familyId: MitigationFamilyId
): Phase5HypothesisRecord | null {
  if (!family || family.hypotheses.length === 0) {
    return null;
  }
  const preferredId = MITIGATION_FAMILY_META[familyId].defaultConditionId;
  return (
    family.hypotheses.find((h) => h.condition_id === preferredId) ?? family.hypotheses[0]
  );
}
