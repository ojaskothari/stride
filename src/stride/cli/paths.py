"""Default file locations for the benchmark and training commands."""

from pathlib import Path

PHRASES = Path("bench/phrases.toml")
LABEL_FIXES = Path("bench/label_fixes.toml")
RECORDINGS = Path("bench/data/recordings")
CLIP_MANIFEST = Path("bench/data/manifests/clips.jsonl")
SPLITS = Path("bench/splits.toml")
NOISE_SOURCES = Path("bench/noise_sources.toml")
NOISE_ROOT = Path("bench/data/noise")
NOISE_MANIFEST = Path("bench/data/manifests/noise.jsonl")
GRID = Path("bench/data/manifests/mixes.jsonl")
RESULTS = Path("bench/data/results")
REPORTS = Path("bench/reports")
BASELINE = "base.en__none__prompt__beam5"  # what the app shipped with before the benchmark
