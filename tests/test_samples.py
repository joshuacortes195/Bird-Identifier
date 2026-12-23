"""Keeps the sample photos, their list and the credits in step."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from wildlife.data.taxonomy import load_taxonomy
from wildlife.eval.ood import base_name

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "frontend/public/samples"
SAMPLES = json.loads((ROOT / "frontend/src/samples.json").read_text(encoding="utf-8"))


def test_every_photo_is_listed_and_credited():
    assert {s["file"] for s in SAMPLES} == {p.name for p in FOLDER.glob("*.jpg")}
    credits = (FOLDER / "CREDITS.md").read_text(encoding="utf-8")
    for s in SAMPLES:
        # the photo's own row has to carry the name, the photographer and the link
        row = next(line for line in credits.splitlines() if line.startswith(f"| `{s['file']}`"))
        assert s["name"] in row and s["credit"] in row and s["source"] in row
        assert s["license"]


def test_every_sample_is_a_bird_the_model_knows():
    known = {base_name(c) for c in load_taxonomy(ROOT / "configs/taxonomy/birds.yaml").class_names}
    for s in SAMPLES:
        assert base_name(s["name"]) in known


def test_photos_are_small_enough_for_the_web():
    for s in SAMPLES:
        path = FOLDER / s["file"]
        assert path.stat().st_size < 200_000
        with Image.open(path) as im:
            assert max(im.size) <= 1000
