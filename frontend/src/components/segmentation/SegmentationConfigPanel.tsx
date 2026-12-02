import { Play, ShieldCheck, Square } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { InferenceLifecycleStage } from "@/hooks/use-segmentation";
import { ANATOMICAL_CLASS_SPEC } from "@/theme/theme-context";
import type { CheckpointOverview, HealthResponse, ModelSpecification } from "@/types/api";
import { shortenSha256 } from "@/utils/formatters";

export type CorruptionFamilyOption =
  | "clean"
  | "gaussian_noise"
  | "gaussian_blur"
  | "contrast_reduction";

export type SeverityTierOption = "mild" | "moderate" | "severe";
export type RestorationModeOption = "none" | "clahe" | "median";

export interface SegmentationFormConfig {
  checkpointId: string;
  corruptionType: CorruptionFamilyOption;
  severity: SeverityTierOption;
  noiseSeed: string;
  restorationMode: RestorationModeOption;
  morphology: boolean;
}

export const CORRUPTION_OPTIONS: Array<{
  value: CorruptionFamilyOption;
  label: string;
  tierLabels?: Record<SeverityTierOption, string>;
}> = [
  { value: "clean", label: "Clean Input (Unperturbed Baseline)" },
  {
    value: "gaussian_noise",
    label: "Gaussian Noise (Additive normalized std)",
    tierLabels: {
      mild: "Mild (std = 0.02)",
      moderate: "Moderate (std = 0.05)",
      severe: "Severe (std = 0.10)",
    },
  },
  {
    value: "gaussian_blur",
    label: "Gaussian Blur (Isotropic σ px)",
    tierLabels: {
      mild: "Mild (σ = 0.75 px)",
      moderate: "Moderate (σ = 1.50 px)",
      severe: "Severe (σ = 2.50 px)",
    },
  },
  {
    value: "contrast_reduction",
    label: "Contrast Reduction (Linear factor α)",
    tierLabels: {
      mild: "Mild (α = 0.75)",
      moderate: "Moderate (α = 0.50)",
      severe: "Severe (α = 0.25)",
    },
  },
];

interface SegmentationConfigPanelProps {
  model: ModelSpecification | undefined;
  checkpoints: CheckpointOverview[];
  health: HealthResponse | undefined;
  config: SegmentationFormConfig;
  onChangeConfig: (updater: (prev: SegmentationFormConfig) => SegmentationFormConfig) => void;
  canRun: boolean;
  isRunning: boolean;
  lifecycleStage: InferenceLifecycleStage;
  onRunSegmentation: () => void;
  onCancelSegmentation: () => void;
  error: Error | null;
}

/** Section B: Verified model/checkpoint config, optional research stress/mitigation controls, and synchronous run trigger. */
export function SegmentationConfigPanel({
  model,
  checkpoints,
  health,
  config,
  onChangeConfig,
  canRun,
  isRunning,
  lifecycleStage,
  onRunSegmentation,
  onCancelSegmentation,
  error,
}: SegmentationConfigPanelProps) {
  const selectedCheckpoint =
    checkpoints.find((c) => c.checkpoint_id === config.checkpointId) ?? checkpoints[0];
  const selectedCorruptionMeta = CORRUPTION_OPTIONS.find(
    (opt) => opt.value === config.corruptionType
  );

  const stageLabel =
    lifecycleStage === "submitting"
      ? "Submitting synchronous inference request…"
      : "Running LightweightUNet2D inference & packaging masks…";

  return (
    <section aria-labelledby="seg-config-heading" className="rounded-card border border-border-subtle bg-surface p-4 space-y-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 id="seg-config-heading" className="text-base font-semibold text-ink">
            Segmentation Configuration
          </h2>
          <p className="mt-0.5 text-[11px] text-ink-secondary">
            Synchronous single-slice execution via POST /api/v1/inference/segment
          </p>
        </div>
        {health && (
          <StatusBadge tone={health.model_initialized ? "success" : "warning"}>
            {health.device_active.toUpperCase()}
          </StatusBadge>
        )}
      </div>

      {/* Verified Model & Checkpoint Info */}
      <div className="rounded-xl border border-border-subtle bg-surface-secondary/40 p-3 text-xs space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="font-medium text-ink-secondary">Architecture</span>
          <span className="font-semibold text-ink">
            {model?.architecture ?? "LightweightUNet2D"} ({model?.out_channels ?? 4} classes)
          </span>
        </div>

        <div>
          <label htmlFor="checkpoint-select" className="block text-[11px] font-medium text-ink-secondary">
            Verified Checkpoint Registry
          </label>
          <select
            id="checkpoint-select"
            value={config.checkpointId}
            disabled={isRunning || checkpoints.length === 0}
            onChange={(e) =>
              onChangeConfig((prev) => ({ ...prev, checkpointId: e.target.value }))
            }
            className="mt-1 w-full rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-xs text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {checkpoints.map((ckpt) => (
              <option key={ckpt.checkpoint_id} value={ckpt.checkpoint_id}>
                {ckpt.checkpoint_id} (Ep {ckpt.best_epoch ?? "?"}/{ckpt.epochs_completed})
              </option>
            ))}
          </select>
        </div>

        {selectedCheckpoint && (
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="inline-flex items-center gap-1 text-ink-secondary">
              <ShieldCheck className="h-3.5 w-3.5 text-status-success" aria-hidden="true" />
              SHA-256: <span className="font-mono text-ink">{shortenSha256(selectedCheckpoint.verified_sha256 ?? selectedCheckpoint.expected_sha256, 10)}</span>
            </span>
            <StatusBadge tone={selectedCheckpoint.integrity_verified ? "success" : "error"}>
              {selectedCheckpoint.integrity_verified ? "Verified" : "Unverified"}
            </StatusBadge>
          </div>
        )}

        {/* Fixed Anatomical Class Mapping */}
        <div className="flex flex-wrap gap-1.5 border-t border-border-subtle pt-2">
          {ANATOMICAL_CLASS_SPEC.map((cls) => (
            <span
              key={cls.id}
              className="inline-flex items-center gap-1 rounded-md border border-border-subtle bg-surface px-1.5 py-0.5 text-[10px] text-ink"
            >
              <span
                className="h-2 w-2 rounded-sm"
                style={{ backgroundColor: cls.cssVar }}
                aria-hidden="true"
              />
              {cls.id}: {cls.code}
            </span>
          ))}
        </div>
      </div>

      {/* Controlled Corruption Options */}
      <div className="space-y-2">
        <label htmlFor="corruption-select" className="block text-xs font-medium text-ink-secondary">
          Controlled Image-Quality Condition
        </label>
        <select
          id="corruption-select"
          value={config.corruptionType}
          disabled={isRunning}
          onChange={(e) =>
            onChangeConfig((prev) => ({
              ...prev,
              corruptionType: e.target.value as CorruptionFamilyOption,
            }))
          }
          className="w-full rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 text-xs text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          {CORRUPTION_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>

        {config.corruptionType !== "clean" && selectedCorruptionMeta?.tierLabels && (
          <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="Registered corruption severity">
            {(["mild", "moderate", "severe"] as SeverityTierOption[]).map((tier) => (
              <button
                key={tier}
                type="button"
                disabled={isRunning}
                aria-pressed={config.severity === tier}
                onClick={() => onChangeConfig((prev) => ({ ...prev, severity: tier }))}
                title={selectedCorruptionMeta.tierLabels?.[tier]}
                className={`rounded-lg border px-2 py-1 text-[11px] font-medium capitalize transition-colors ${
                  config.severity === tier
                    ? "border-accent bg-accent-subtle text-accent"
                    : "border-border-subtle bg-surface-secondary/50 text-ink-secondary hover:text-ink"
                }`}
              >
                {selectedCorruptionMeta.tierLabels?.[tier]}
              </button>
            ))}
          </div>
        )}

        {config.corruptionType === "gaussian_noise" && (
          <div>
            <label htmlFor="noise-seed-input" className="block text-[11px] text-ink-secondary">
              Optional Deterministic Noise Seed (blank = research manifest seed)
            </label>
            <input
              id="noise-seed-input"
              type="number"
              min={0}
              step={1}
              value={config.noiseSeed}
              disabled={isRunning}
              onChange={(e) => onChangeConfig((prev) => ({ ...prev, noiseSeed: e.target.value }))}
              placeholder="Auto (42 + idx*17 + slice)"
              className="mt-1 w-full rounded-lg border border-border-subtle bg-surface px-2.5 py-1.5 font-mono text-xs text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            />
          </div>
        )}
      </div>

      {/* Supported Phase 5 Interventions */}
      <div className="space-y-2 border-t border-border-subtle pt-3">
        <div className="text-xs font-medium text-ink-secondary">
          Optional Locked Mitigation Protocol
        </div>
        <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="Preprocessing restoration">
          {(
            [
              { id: "none", label: "None" },
              { id: "clahe", label: "CLAHE (0.01)" },
              { id: "median", label: "Median (3×3)" },
            ] as const
          ).map((mode) => (
            <button
              key={mode.id}
              type="button"
              disabled={isRunning}
              aria-pressed={config.restorationMode === mode.id}
              onClick={() =>
                onChangeConfig((prev) => ({ ...prev, restorationMode: mode.id }))
              }
              className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium transition-colors ${
                config.restorationMode === mode.id
                  ? "border-accent bg-accent-subtle text-accent"
                  : "border-border-subtle bg-surface-secondary/50 text-ink-secondary hover:text-ink"
              }`}
            >
              {mode.label}
            </button>
          ))}
        </div>

        <label className="flex cursor-pointer items-start gap-2 rounded-lg border border-border-subtle bg-surface-secondary/30 p-2.5 text-xs">
          <input
            type="checkbox"
            checked={config.morphology}
            disabled={isRunning}
            onChange={(e) =>
              onChangeConfig((prev) => ({ ...prev, morphology: e.target.checked }))
            }
            className="mt-0.5 h-3.5 w-3.5 accent-[var(--accent)]"
          />
          <div>
            <span className="font-medium text-ink">Morphological Post-Processing</span>
            <span className="block text-[11px] text-ink-secondary">
              LCC + small component removal (RV≥30, MYO≥50, LV≥30 px) &amp; MYO hole fill ≤16 px
            </span>
          </div>
        </label>
      </div>

      {/* Synchronous Run Action & Honest Indeterminate Progress */}
      <div className="space-y-2.5 pt-1">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!canRun || isRunning || !selectedCheckpoint?.integrity_verified}
            onClick={onRunSegmentation}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent dark:text-slate-950"
          >
            <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
            <span>{isRunning ? "Running Inference…" : "Run Segmentation"}</span>
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={onCancelSegmentation}
              aria-label="Cancel inference request"
              className="inline-flex items-center gap-1 rounded-xl border border-border-subtle bg-surface px-3 py-2.5 text-xs font-medium text-ink-secondary hover:border-accent hover:text-ink"
            >
              <Square className="h-3 w-3 fill-current" aria-hidden="true" />
              <span>Cancel</span>
            </button>
          )}
        </div>

        {isRunning && (
          <div
            role="status"
            aria-live="polite"
            className="space-y-1.5 rounded-lg border border-border-subtle bg-surface-secondary/50 p-2.5 text-[11px] text-ink-secondary"
          >
            <div className="flex items-center justify-between">
              <span className="font-medium text-ink">{stageLabel}</span>
              <span>Synchronous</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-border-subtle">
              <div className="animate-indeterminate-bar h-full w-1/3 rounded-full bg-accent" />
            </div>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="animate-workstation-enter rounded-lg border border-border-subtle bg-[var(--status-error-bg)] p-2.5 text-xs text-status-error"
          >
            <div className="font-semibold">Inference Failed</div>
            <p className="mt-0.5 text-[11px]">{error.message}</p>
          </div>
        )}
      </div>
    </section>
  );
}
