import { useEffect, useState } from "react";

export interface OverviewSectionItem {
  id: string;
  label: string;
}

export const OVERVIEW_SECTIONS: OverviewSectionItem[] = [
  { id: "baseline-performance", label: "Baseline Performance" },
  { id: "phase4-robustness", label: "Phase 4 Robustness Findings" },
  { id: "phase5-mitigation", label: "Phase 5 Mitigation Findings" },
  { id: "performance-comparison", label: "Performance Comparison" },
  { id: "experiment-overview", label: "Research Experiment Overview" },
];

/** Compact sticky in-page anchor navigation for jumping between Overview sections. */
export function OverviewSectionNav() {
  const [activeId, setActiveId] = useState<string>(OVERVIEW_SECTIONS[0].id);

  useEffect(() => {
    if (typeof window === "undefined" || typeof IntersectionObserver === "undefined") {
      return undefined;
    }

    const elements = OVERVIEW_SECTIONS.map((s) => document.getElementById(s.id)).filter(
      (el): el is HTMLElement => el !== null
    );
    if (elements.length === 0) {
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-90px 0px -55% 0px", threshold: 0.05 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  const handleNavigate = (sectionId: string) => {
    setActiveId(sectionId);
    const target = document.getElementById(sectionId);
    if (target && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  return (
    <nav
      aria-label="Overview section navigation"
      className="sticky top-14 z-20 -mx-1 overflow-x-auto rounded-card border border-border-subtle bg-surface/95 px-2 py-1.5 backdrop-blur-sm"
    >
      <ul className="flex min-w-max items-center gap-1">
        {OVERVIEW_SECTIONS.map((section) => {
          const isActive = activeId === section.id;
          return (
            <li key={section.id}>
              <a
                href={`#${section.id}`}
                onClick={(e) => {
                  e.preventDefault();
                  handleNavigate(section.id);
                }}
                aria-current={isActive ? "true" : undefined}
                className={`inline-block whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                  isActive
                    ? "bg-accent-subtle text-accent"
                    : "text-ink-secondary hover:bg-surface-secondary hover:text-ink"
                }`}
              >
                {section.label}
              </a>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
