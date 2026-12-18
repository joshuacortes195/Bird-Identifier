import { useSpeciesInfo } from "../hooks/useSpeciesInfo";
import { ExternalLinkIcon } from "../icons";
import { SkeletonLines, SkeletonSwap } from "../ui";
import { ConservationBar } from "./ConservationBar";

/** Reference card for the top prediction: Wikipedia summary, IUCN conservation bar, and a
 *  "Learn more" link to the cited source. All data is fetched live — nothing is invented. */
export function SpeciesInfo({ commonName }: { commonName: string }) {
  const state = useSpeciesInfo(commonName);
  const loading = state.status === "loading";

  // the card's real content, only once the info has loaded
  const info = state.status === "success" ? state.info : null;

  return (
    // the skeleton sits in the same spot as the card, so the results don't jump when the info lands
    <SkeletonSwap
      loading={loading}
      skeleton={
        <div className="space-y-4 rounded-2xl border border-border bg-surface p-5 shadow-[var(--shadow)]">
          <p className="text-sm text-muted">Looking up species info…</p>
          <SkeletonLines lines={4} />
        </div>
      }
    >
      {/* no info for this species, a short note instead of the card */}
      {!info && (
        <div className="rounded-2xl border border-border bg-surface p-5 text-sm text-muted shadow-[var(--shadow)]">
          No verified reference info found for this species.
        </div>
      )}

      {info && (
        <div className="space-y-4 rounded-2xl border border-border bg-surface p-5 shadow-[var(--shadow)]">
          <p className="text-sm leading-relaxed text-muted">{info.extract}</p>

          {info.conservation && <ConservationBar conservation={info.conservation} />}

          {/* wikipedia link and where the data came from */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            {/* wikipedia link, 44px tall tap target */}
            <a
              href={info.url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex min-h-11 items-center gap-1 text-sm font-medium text-primary hover:underline"
            >
              Learn more on Wikipedia
              <ExternalLinkIcon width={15} height={15} />
            </a>
            <span className="text-[11px] text-muted">Source: Wikipedia / Wikidata</span>
          </div>
        </div>
      )}
    </SkeletonSwap>
  );
}
