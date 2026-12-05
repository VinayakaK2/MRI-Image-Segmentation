import { StatusBadge } from "@/components/common/StatusBadge";
import type { OverviewResponse } from "@/types/api";

interface OverviewHeaderProps {
  overview: OverviewResponse | undefined;
}

/** Section A: Spacious editorial header displaying page title, clinical focus, and metadata pills. */
export function OverviewHeader({ overview }: OverviewHeaderProps) {
  return (
    <section
      aria-labelledby="overview-page-title"
      className="flex flex-col gap-4 pb-2 pt-1 sm:flex-row sm:items-end sm:justify-between"
    >
      <div className="max-w-2xl space-y-1.5">
        <h1
          id="overview-page-title"
          className="text-2xl font-semibold tracking-[-0.02em] text-ink sm:text-[30px]"
        >
          Research Overview
        </h1>
        <p className="text-[15px] leading-relaxed text-ink-secondary">
          Clinical synthesis of cardiac MRI segmentation robustness and mitigation experiments.
        </p>
      </div>

      {overview && (
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="accent">{overview.model.architecture}</StatusBadge>
          <StatusBadge tone="neutral">
            {overview.dataset.dataset_name.split(" ")[0]} · {overview.dataset.evaluated_phase}
          </StatusBadge>
        </div>
      )}
    </section>
  );
}
