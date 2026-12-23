import { useEffect, useRef, useState } from "react";
import samples from "../samples.json";

interface SamplePhotosProps {
  onSelect: (file: File) => void;
  disabled?: boolean;
}

// the row of birds you can try without your own photo, the list lives in samples.json
export function SamplePhotos({ onSelect, disabled }: SamplePhotosProps) {
  const [failed, setFailed] = useState(false);
  const request = useRef<AbortController | null>(null);

  // drops a sample that's still loading when the page moves on
  useEffect(() => () => request.current?.abort(), []);

  // grabs the sample and hands it over like a normal upload
  async function trySample(filename: string) {
    // a second tap replaces the first one
    request.current?.abort();
    const ctrl = new AbortController();
    request.current = ctrl;
    setFailed(false);
    try {
      const res = await fetch(`/samples/${filename}`, { signal: ctrl.signal });
      if (!res.ok) throw new Error("sample missing");
      const blob = await res.blob();
      onSelect(new File([blob], filename, { type: "image/jpeg" }));
    } catch {
      if (!ctrl.signal.aborted) setFailed(true);
    }
  }

  return (
    <section aria-labelledby="samples-title" className="mt-6">
      <h3 id="samples-title" className="text-center text-sm text-muted">
        No bird photo? Tap one of these.
      </h3>

      {/* five across on every screen size */}
      <ul className="mt-3 grid grid-cols-5 gap-2 sm:gap-3">
        {samples.map((s) => (
          <li key={s.file}>
            <button
              type="button"
              disabled={disabled}
              onClick={() => void trySample(s.file)}
              className="group block w-full rounded-xl text-center disabled:opacity-60"
            >
              <img
                src={`/samples/${s.file}`}
                alt=""
                className="aspect-square w-full rounded-xl border border-border object-cover transition-colors group-hover:border-primary"
              />
              {/* bird name under the photo, so you can check the answer */}
              <span className="mt-1.5 block text-xs leading-tight font-medium">{s.name}</span>
              {s.note && <span className="mt-0.5 block text-xs text-muted">{s.note}</span>}
            </button>
          </li>
        ))}
      </ul>

      {failed && (
        <p role="alert" className="mt-3 text-center text-sm text-danger">
          That sample didn't load. Try another one.
        </p>
      )}

      {/* who took the photos */}
      <p className="mt-3 text-center text-xs text-muted">
        Photos: US Fish and Wildlife Service, public domain.
      </p>
    </section>
  );
}
