import { ApiClientError, postApiJson } from "@/services/api/client";
import type { SegmentRequest, SegmentResponse } from "@/types/api";

/** Validates structural consistency and spatial dimensions of a synchronous inference response. */
function assertValidSegmentResponse(data: SegmentResponse, request: SegmentRequest): SegmentResponse {
  if (!data || !data.metadata || !data.geometry) {
    throw new ApiClientError(
      "Inference response is missing required metadata or geometry fields.",
      "invalid_response",
      200,
      "INVALID_SEGMENT_RESPONSE"
    );
  }
  if (
    data.metadata.patient_id !== request.patient_id ||
    data.metadata.slice_index !== request.slice_index
  ) {
    throw new ApiClientError(
      "Inference response metadata does not match the requested patient or slice.",
      "invalid_response",
      200,
      "MISMATCHED_SLICE_RESPONSE"
    );
  }
  const { model_height, model_width, original_height, original_width } = data.geometry;
  if (
    data.model_space_mask.height !== model_height ||
    data.model_space_mask.width !== model_width ||
    data.raw_model_space_mask.height !== model_height ||
    data.raw_model_space_mask.width !== model_width
  ) {
    throw new ApiClientError(
      "Model-space mask dimensions conflict with returned geometry metadata.",
      "invalid_response",
      200,
      "DIMENSION_MISMATCH"
    );
  }
  if (
    data.display_space_mask.height !== original_height ||
    data.display_space_mask.width !== original_width ||
    data.input_preview_display_space.height !== original_height ||
    data.input_preview_display_space.width !== original_width
  ) {
    throw new ApiClientError(
      "Display-space image and mask dimensions conflict with original slice geometry.",
      "invalid_response",
      200,
      "DIMENSION_MISMATCH"
    );
  }
  if (data.ground_truth_available && data.ground_truth_model_space_mask) {
    const gt = data.ground_truth_model_space_mask;
    if (gt.height !== model_height || gt.width !== model_width) {
      throw new ApiClientError(
        "Ground-truth mask dimensions do not match standardized model space.",
        "invalid_response",
        200,
        "GT_DIMENSION_MISMATCH"
      );
    }
  }
  return data;
}

/** Executes synchronous single-slice cardiac MRI segmentation via POST /api/v1/inference/segment. */
export async function executeSegmentationInference(
  payload: SegmentRequest,
  signal?: AbortSignal
): Promise<SegmentResponse> {
  const response = await postApiJson<SegmentResponse>("/api/v1/inference/segment", payload, {
    signal,
    timeoutMs: 30000,
  });
  return assertValidSegmentResponse(response, payload);
}
