"""Paths and settings. Every setting can be overridden with an environment variable of the same name."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("WPA_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = Path(os.environ.get("WPA_RAW", DATA / "raw"))
INDEX = Path(os.environ.get("WPA_INDEX", DATA / "index"))
DERIVED = DATA / "derived"
DEMO = DATA / "demo"
STATE = Path(os.environ.get("WPA_STATE", ROOT / "state"))
RESULTS = ROOT / "results"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("WPA_MODEL", "qwen3.5:4b")
LLM_BACKEND = os.environ.get("WPA_LLM_BACKEND", "ollama")   # ollama | stub
CORPUS = os.environ.get("WPA_CORPUS", "apache")              # apache | demo

# Fixed clock for the mock enterprise services and the evaluation (ISO 8601, Singapore time).
NOW = os.environ.get("WPA_NOW", "2026-12-01T09:00:00+08:00")
TIMEZONE = "+08:00"
