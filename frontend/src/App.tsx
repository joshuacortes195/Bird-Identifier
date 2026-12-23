import { useCallback, useEffect, useLayoutEffect, useState } from "react";
import { getHealth } from "./api/client";
import type { PredictResponse } from "./api/types";
import { Dropzone } from "./components/Dropzone";
import { Footer } from "./components/Footer";
import { Header } from "./components/Header";
import { ImagePreview } from "./components/ImagePreview";
import { OtherPredictions } from "./components/OtherPredictions";
import { RecentUploads, type RecentItem } from "./components/RecentUploads";
import { ResultsPanel } from "./components/ResultsPanel";
import { SamplePhotos } from "./components/SamplePhotos";
import { ErrorState, LoadingState } from "./components/States";
import { usePredict } from "./hooks/usePredict";
import { shouldEnter } from "./lib/entrance";
import { flockIn } from "./lib/flock";
import { formatBytes, type PreparedImage } from "./lib/image";

const HISTORY_LIMIT = 8;

export default function App() {
  const [recents, setRecents] = useState<RecentItem[]>([]);
  // the flock flies on the first visit of a session, worked out once
  const [enter] = useState(shouldEnter);

  // plays over the page while everything underneath loads and works like normal
  useLayoutEffect(() => {
    if (enter) return flockIn();
  }, [enter]);

  // wakes the free server as soon as the page opens, so it's booting while you pick a photo
  useEffect(() => {
    const ctrl = new AbortController();
    getHealth(ctrl.signal).catch(() => {});
    return () => ctrl.abort();
  }, []);

  const handleIdentified = useCallback((result: PredictResponse, prepared: PreparedImage) => {
    const item: RecentItem = {
      id: crypto.randomUUID(),
      thumbUrl: URL.createObjectURL(prepared.blob),
      commonName: result.top_prediction.common_name,
      confidence: result.top_prediction.confidence,
      file: new File([prepared.blob], prepared.filename, {
        type: prepared.blob.type || "image/jpeg",
      }),
    };
    setRecents((prev) => {
      const combined = [item, ...prev];
      combined.slice(HISTORY_LIMIT).forEach((d) => URL.revokeObjectURL(d.thumbUrl));
      return combined.slice(0, HISTORY_LIMIT);
    });
  }, []);

  const p = usePredict({ topK: 5, onIdentified: handleIdentified });
  const hasImage = p.prepared !== null;

  return (
    <div className="flex min-h-dvh flex-col">
      <Header />

      <main className="mx-auto w-full max-w-3xl flex-1 px-5 py-4">
        {!hasImage ? (
          <div className="pt-4">
            <Dropzone onSelect={p.selectFile} disabled={p.status === "preparing"} />
            {/* birds to try when you don't have your own photo */}
            <SamplePhotos onSelect={p.selectFile} disabled={p.status === "preparing"} />
            <RecentUploads items={recents} onSelect={p.selectFile} />
          </div>
        ) : (
          // Mobile stacks in DOM order (image, best match, other possibilities);
          // desktop places image + runner-ups in the left column, results on the right.
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 lg:gap-6">
            {/* min-w-0 stops a wide child from pushing the grid past the phone width */}
            <div className="min-w-0 lg:col-start-1 lg:row-start-1">
              {p.prepared && (
                <ImagePreview
                  previewUrl={p.prepared.previewUrl}
                  filename={p.prepared.filename}
                  sizeLabel={formatBytes(p.prepared.blob.size)}
                  downscaled={p.prepared.downscaled}
                  onReset={p.reset}
                  // the new photo button fills while the model is running
                  busy={p.status === "loading"}
                />
              )}
            </div>

            {/* results column, right side on desktop */}
            <div className="min-w-0 lg:col-start-2 lg:row-span-2 lg:row-start-1">
              {p.status === "loading" && <LoadingState onCancel={p.reset} waking={p.waking} />}
              {p.status === "error" && p.error && (
                <ErrorState code={p.error.code} message={p.error.message} onRetry={p.reset} />
              )}
              {p.status === "success" && p.result && <ResultsPanel result={p.result} />}
            </div>

            {p.status === "success" && p.result && (
              <div className="min-w-0 lg:col-start-1 lg:row-start-2 lg:self-start">
                <OtherPredictions predictions={p.result.predictions.slice(1)} />
              </div>
            )}
          </div>
        )}
      </main>

      <Footer />
    </div>
  );
}
