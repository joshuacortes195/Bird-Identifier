#!/usr/bin/env python
"""Measure the live INT8 model against the full-precision one on NABirds test photos.

    python scripts/measure_int8.py                # 2,000 random test photos
    python scripts/measure_int8.py --limit 0      # all of them, takes hours
    python scripts/measure_int8.py --calibrate    # also fit a temperature for INT8

Needs the prepared NABirds data and both models in outputs/serving (scripts/export.py makes
them). No GPU and no PyTorch. Writes results/int8_accuracy.json and results/int8_accuracy.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wildlife.data.imageio import load_image  # noqa: E402
from wildlife.data.schema import Sample, read_manifest  # noqa: E402
from wildlife.data.taxonomy import load_taxonomy  # noqa: E402
from wildlife.eval.calibration import (  # noqa: E402
    apply_temperature,
    calibration,
    fit_temperature,
)
from wildlife.eval.compare import accuracy_report, paired_difference  # noqa: E402
from wildlife.serve.preprocess import preprocess  # noqa: E402


def pick(samples: list[Sample], limit: int, seed: int) -> list[Sample]:
    # random photos, same ones every time for the same seed. 0 means all of them
    if limit <= 0 or limit >= len(samples):
        return samples
    idx = np.random.default_rng(seed).choice(len(samples), size=limit, replace=False)
    return [samples[i] for i in sorted(idx)]


def open_model(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_models(sessions: list, samples: list[Sample], image_root: Path) -> list[np.ndarray]:
    # every photo goes through the same prep the live app uses, one at a time like the live app
    rows: list[list[np.ndarray]] = [[] for _ in sessions]
    start = time.time()
    for i, s in enumerate(samples, start=1):
        x = preprocess(load_image(image_root / s.image_path))
        for out, sess in zip(rows, sessions, strict=True):
            out.append(sess.run(None, {sess.get_inputs()[0].name: x})[0][0])
        if i % 100 == 0 or i == len(samples):
            print(f"  {i}/{len(samples)} photos, {time.time() - start:.0f}s", flush=True)
    return [np.stack(r) for r in rows]


def labels(samples: list[Sample]) -> np.ndarray:
    return np.array([s.class_idx for s in samples])


def check_labels(samples: list[Sample], taxonomy) -> None:
    # stops if the data and the app number the birds differently, the score would be junk
    for s in samples:
        if taxonomy[s.class_idx].class_id != s.class_id:
            raise SystemExit(f"Label mismatch on {s.image_path}, prepare the data again.")


def sha256(path: Path) -> str:
    # says exactly which model file was measured
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def render(r: dict) -> str:
    # the readable version of the json
    def row(name: str, m: dict) -> str:
        cells = [
            f"{m[k]['accuracy']:.2%} ({m[k]['low95']:.2%} to {m[k]['high95']:.2%})"
            for k in ("top1", "top5")
        ]
        return f"| {name} | {cells[0]} | {cells[1]} |"

    d = r["top1_difference"]
    lines = [
        "# INT8 against full precision",
        "",
        f"{r['num_images']:,} of {r['test_images']:,} NABirds test photos (seed {r['seed']}), "
        "same photos and same prep for both models. Ranges are 95%.",
        "",
        "| Model | Top-1 | Top-5 |",
        "| --- | --- | --- |",
        row("Full precision", r["fp32"]),
        row("INT8 (live)", r["int8"]),
        "",
        f"INT8 minus full precision, top-1: {d['difference'] * 100:+.2f} points, "
        f"margin of error {d['margin95'] * 100:.2f} points.",
        f"Both models gave the same first answer on {r['same_top1']:.2%} of the photos.",
    ]
    if "int8_calibration" in r:
        c = r["int8_calibration"]
        lines += [
            "",
            f"Temperature for INT8, fit on {c['val_images']:,} validation photos: "
            f"T = {c['temperature']:.3f}. ECE on the test photos above: "
            f"{c['ece_before']:.4f} before, {c['ece_after']:.4f} after.",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--int8", type=Path, default=REPO_ROOT / "outputs/serving/model.int8.onnx")
    p.add_argument("--fp32", type=Path, default=REPO_ROOT / "outputs/serving/model.onnx")
    p.add_argument("--data", type=Path, default=REPO_ROOT / "data/processed/nabirds")
    p.add_argument("--image-root", type=Path, default=REPO_ROOT / "data/raw/nabirds")
    p.add_argument("--taxonomy", type=Path, default=REPO_ROOT / "configs/taxonomy/birds.yaml")
    p.add_argument("--limit", type=int, default=2000, help="test photos to use, 0 for all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibrate", action="store_true", help="also fit a temperature for INT8")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    args = p.parse_args()

    # check everything is here before starting a long run
    needed = [args.int8, args.fp32, args.data / "test.csv", args.taxonomy]
    if args.calibrate:
        needed.append(args.data / "val.csv")
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit("Missing: " + ", ".join(missing))

    taxonomy = load_taxonomy(args.taxonomy)
    everything = read_manifest(args.data / "test.csv")
    samples = pick(everything, args.limit, args.seed)
    check_labels(samples, taxonomy)

    small, full = open_model(args.int8), open_model(args.fp32)
    print(f"Running both models on {len(samples)} test photos")
    int8, fp32 = run_models([small, full], samples, args.image_root)
    y = labels(samples)

    result = {
        "num_images": len(samples),
        "test_images": len(everything),
        "seed": args.seed,
        "int8_sha256": sha256(args.int8),
        "fp32_sha256": sha256(args.fp32),
        "int8": accuracy_report(int8, y),
        "fp32": accuracy_report(fp32, y),
        "top1_difference": paired_difference(int8, fp32, y),
        "same_top1": float((int8.argmax(axis=1) == fp32.argmax(axis=1)).mean()),
    }

    # the temperature comes from validation photos so the test photos stay untouched
    if args.calibrate:
        val = pick(read_manifest(args.data / "val.csv"), args.limit, args.seed)
        check_labels(val, taxonomy)
        print(f"Running INT8 on {len(val)} validation photos")
        (val_logits,) = run_models([small], val, args.image_root)
        t = fit_temperature(val_logits, labels(val))
        result["int8_calibration"] = {
            "temperature": t,
            "val_images": len(val),
            "ece_before": calibration(int8, y).ece,
            "ece_after": calibration(apply_temperature(int8, t), y).ece,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    text = render(result)
    (args.out / "int8_accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "int8_accuracy.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
