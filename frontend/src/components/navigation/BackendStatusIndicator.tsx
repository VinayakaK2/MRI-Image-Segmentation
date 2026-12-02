import { useState } from "react";
import { RefreshCw } from "lucide-react";
import { StatusBadge, type StatusTone } from "@/components/common/StatusBadge";
import { ApiClientError } from "@/services/api/client";
import type { HealthResponse } from "@/types/api";

export type BackendConnectionState = "Initializing" | "Connected" | "Disconnected" | "Error";

interface BackendStatusIndicatorProps {
  health: HealthResponse | undefined;
  isLoading: boolean;
  isError: boolean;
  error: unknown;
  onRefresh: () => void;
  isFetching: boolean;
}

/** Derives explicit backend connectivity state strictly from GET /api/v1/health response. */
export function resolveBackendConnectionState(
  health: HealthResponse | undefined,
  isLoading: boolean,
  isError: boolean,
  error: unknown
): { state: BackendConnectionState; tone: StatusTone; detail: string } {
  if (isLoading && !health) {
    return {
      state: "Initializing",
      tone: "warning",
      detail: "Checking local Research API health…",
    };
  }

  if (isError || !health) {
    const isNetworkError =
      error instanceof ApiClientError && error.kind === "network_unreachable";
    if (isNetworkError) {
      return {
        state: "Disconnected",
        tone: "error",
        detail: "Local Research API is unreachable at http://127.0.0.1:8000.",
      };
    }
    return {
      state: "Error",
      tone: "error",
      detail: error instanceof Error ? error.message : "Backend health check failed.",
    };
  }

  if (health.status === "ok" && health.model_initialized) {
    const pytorchText = health.pytorch_version ? `PyTorch ${health.pytorch_version}` : "PyTorch unavailable";
    return {
      state: "Connected",
      tone: "success",
      detail: `Research API v${health.backend_version} · ${pytorchText} · ${health.device_active.toUpperCase()}`,
    };
  }

  return {
    state: "Error",
    tone: "warning",
    detail:
      health.model_load_error ??
      `Research API v${health.backend_version} status '${health.status}' (model_initialized=${String(health.model_initialized)}).`,
  };
}

/** Compact header indicator displaying live Research API state, verified metadata popover, and refresh control. */
export function BackendStatusIndicator({
  health,
  isLoading,
  isError,
  error,
  onRefresh,
  isFetching,
}: BackendStatusIndicatorProps) {
  const [showDetails, setShowDetails] = useState(false);
  const resolved = resolveBackendConnectionState(health, isLoading, isError, error);

  return (
    <div className="relative flex items-center gap-1.5">
      <button
        type="button"
        onClick={() => setShowDetails((prev) => !prev)}
        onBlur={() => setShowDetails(false)}
        aria-expanded={showDetails}
        aria-label={`Backend status: ${resolved.state}. ${resolved.detail}`}
        title={resolved.detail}
        className="rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
      >
        <StatusBadge tone={resolved.tone} dot>
          <span className="hidden md:inline">Backend:</span>
          <span>{resolved.state}</span>
        </StatusBadge>
      </button>

      {showDetails && (
        <div
          role="status"
          className="absolute right-0 top-full z-40 mt-2 w-72 rounded-xl border border-border-subtle bg-surface p-3 text-xs text-ink shadow-lg"
        >
          <div className="font-semibold text-ink">Local Research API</div>
          <p className="mt-1 font-mono text-[11px] leading-relaxed text-ink-secondary">
            {resolved.detail}
          </p>
        </div>
      )}

      <button
        type="button"
        onClick={onRefresh}
        aria-label="Refresh backend health status"
        title={resolved.detail}
        className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-border-subtle bg-surface text-ink-secondary transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
      >
        <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? "animate-spin" : ""}`} aria-hidden="true" />
      </button>
    </div>
  );
}
