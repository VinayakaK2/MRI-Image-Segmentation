import { ErrorStatePanel } from "@/components/common/StateMessage";
import { CardiacAnatomyShowcaseSection } from "@/components/dashboard/CardiacAnatomyShowcaseSection";
import { CleanBaselineSection } from "@/components/dashboard/CleanBaselineSection";
import { KeyResearchFindingsSection } from "@/components/dashboard/KeyResearchFindingsSection";
import { MitigationNarrativeSection } from "@/components/dashboard/MitigationNarrativeSection";
import { OverviewHeader } from "@/components/dashboard/OverviewHeader";
import { OverviewSectionNav } from "@/components/dashboard/OverviewSectionNav";
import { ResearchConclusionSection } from "@/components/dashboard/ResearchConclusionSection";
import { ResearchIntroductionSection } from "@/components/dashboard/ResearchIntroductionSection";
import { RobustnessNarrativeSection } from "@/components/dashboard/RobustnessNarrativeSection";
import { useExperiments } from "@/hooks/use-experiments";
import { useHealth } from "@/hooks/use-health";
import { useOverview } from "@/hooks/use-overview";
import { ApiClientError } from "@/services/api/client";

function OverviewLoadingSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading research overview" className="space-y-4">
      <div className="h-44 animate-pulse rounded-card border border-border-subtle bg-surface" />
      <div className="h-64 animate-pulse rounded-card border border-border-subtle bg-surface" />
    </div>
  );
}

/** Doctor-first Research Overview (/overview) grounded strictly in canonical FastAPI data. */
export function OverviewPage() {
  const healthQuery = useHealth();
  const overviewQuery = useOverview();
  const experimentsQuery = useExperiments();

  const overviewError = overviewQuery.error;
  const overviewCode =
    overviewError instanceof ApiClientError ? overviewError.errorCode : undefined;

  const experimentsError = experimentsQuery.error;
  const experimentsCode =
    experimentsError instanceof ApiClientError ? experimentsError.errorCode : undefined;

  const backendReady = Boolean(
    healthQuery.data?.status === "ok" && healthQuery.data?.model_initialized
  );

  return (
    <div className="mx-auto max-w-[1060px] space-y-12 pb-16 pt-1 sm:space-y-16">
      {/* Editorial Header */}
      <OverviewHeader overview={overviewQuery.data} />

      {/* Sticky 7-Section Anchor Bar (direct child of full page container so sticky stays pinned) */}
      <OverviewSectionNav />

      {/* Section 1: Research Introduction & Scope */}
      {overviewQuery.isLoading ? (
        <OverviewLoadingSkeleton />
      ) : overviewQuery.isError || !overviewQuery.data ? (
        <ErrorStatePanel
          title="Unable to load backend overview metadata"
          message={
            overviewError instanceof Error
              ? overviewError.message
              : "Failed to retrieve GET /api/v1/overview from the local FastAPI backend."
          }
          code={overviewCode}
          onRetry={() => {
            void healthQuery.refetch();
            void overviewQuery.refetch();
            void experimentsQuery.refetch();
          }}
          isRetrying={overviewQuery.isFetching}
        />
      ) : (
        <ResearchIntroductionSection overview={overviewQuery.data} />
      )}

      {/* Section 2: Prominent Key Research Findings */}
      {experimentsQuery.isLoading ? (
        <div
          aria-busy="true"
          aria-label="Loading Phase 4 and Phase 5 research findings"
          className="h-72 animate-pulse rounded-2xl border border-border-subtle bg-surface"
        />
      ) : experimentsQuery.isError || !experimentsQuery.data ? (
        <ErrorStatePanel
          title="Unable to load Phase 4 and Phase 5 experiment artifacts"
          message={
            experimentsError instanceof Error
              ? experimentsError.message
              : "Failed to retrieve GET /api/v1/experiments from the local FastAPI backend."
          }
          code={experimentsCode}
          onRetry={() => void experimentsQuery.refetch()}
          isRetrying={experimentsQuery.isFetching}
        />
      ) : (
        <KeyResearchFindingsSection
          phase4={experimentsQuery.data.phase4}
          phase5={experimentsQuery.data.phase5}
        />
      )}

      {/* Section 3: Actual ACDC Cardiac MRI & Anatomical Segmentation */}
      {overviewQuery.data && (
        <CardiacAnatomyShowcaseSection backendReady={backendReady} />
      )}

      {/* Section 4: Clean-Test Baseline (Patient-level pooled vs Slice-level) */}
      {overviewQuery.data && (
        <CleanBaselineSection
          overview={overviewQuery.data}
          phase4={experimentsQuery.data?.phase4}
        />
      )}

      {/* Sections 5 & 6: Controlled Robustness & Mitigation Narrative + Level-3 Evidence */}
      {experimentsQuery.data && (
        <>
          <RobustnessNarrativeSection
            experiments={experimentsQuery.data}
            backendReady={backendReady}
          />
          <MitigationNarrativeSection experiments={experimentsQuery.data} />
        </>
      )}

      {/* Section 7: Final Research Conclusion & Limitations */}
      <ResearchConclusionSection />
    </div>
  );
}
