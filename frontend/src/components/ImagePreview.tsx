import { useEffect, useState } from "react";
import { UploadIcon } from "../icons";
import { ProgressButton } from "../ui";

interface ImagePreviewProps {
  previewUrl: string;
  filename: string;
  sizeLabel: string;
  downscaled: boolean;
  onReset: () => void;
  // true while the model is running on this photo
  busy?: boolean;
}

export function ImagePreview({
  previewUrl,
  filename,
  sizeLabel,
  downscaled,
  onReset,
  busy = false,
}: ImagePreviewProps) {
  // the kit only starts the fill on a change, so this waits one paint before it follows busy
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    setArmed(true);
  }, []);

  return (
    <div className="rounded-2xl border border-border bg-surface p-3 shadow-[var(--shadow)]">
      <div className="overflow-hidden rounded-xl bg-black">
        <img
          src={previewUrl}
          alt="Your uploaded bird photo"
          className="mx-auto max-h-[42vh] w-full object-contain"
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 px-1">
        <p className="min-w-0 truncate text-xs text-muted">
          <span className="text-fg">{filename}</span> · {sizeLabel}
          {downscaled && " · downscaled for upload"}
        </p>

        {/* fills while the model runs on this photo, then goes back to normal */}
        <ProgressButton
          type="button"
          onClick={onReset}
          pending={armed && busy}
          className="inline-flex h-11 items-center gap-1.5 rounded-lg bg-primary px-3 text-sm font-medium text-primary-fg transition-colors hover:bg-primary-hover"
        >
          {/* icon and label kept in one row inside the button */}
          <span className="inline-flex items-center gap-1.5">
            <UploadIcon width={16} height={16} />
            New photo
          </span>
        </ProgressButton>
      </div>
    </div>
  );
}
