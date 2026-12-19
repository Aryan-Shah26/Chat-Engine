"""Everything needed to say "this number came from exactly this data, code and config"."""

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

from benchmark.questions import fingerprint
from src.core.config import settings

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "eval_corpus"
MANIFEST = ROOT / "benchmark" / "datasets" / "corpus_manifest.json"
PACKAGES = ("pymupdf", "sentence-transformers", "chromadb", "langchain-community", "rank-bm25", "torch")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha() -> str:
    """Hash of the code that affects results, independent of git state (the tree is often dirty)."""
    files = sorted([*ROOT.glob("src/**/*.py"), ROOT / "benchmark" / "run.py", ROOT / "benchmark" / "ablate.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(ROOT).as_posix().encode() + f.read_bytes())
    return h.hexdigest()


def corpus_hashes() -> dict[str, str]:
    return {p.name: sha256(p) for p in sorted(CORPUS.glob("*.pdf"))}


def check_corpus() -> dict[str, str]:
    """First call pins the manifest; later calls refuse to run if a PDF changed (arXiv revises papers)."""
    now = corpus_hashes()
    if not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(now, indent=2), encoding="utf-8")
        return now
    pinned = json.loads(MANIFEST.read_text(encoding="utf-8"))
    drift = {k for k in now.keys() | pinned.keys() if now.get(k) != pinned.get(k)}
    if drift:
        raise SystemExit(f"Corpus differs from {MANIFEST.name}: {sorted(drift)}. Results would not be comparable.")
    return now


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def snapshot(spec: str, items: list[dict]) -> dict:
    cfg = settings.model_dump()
    cfg.pop("groq_api_key", None)
    pkgs = {}
    for p in PACKAGES:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None
    return {
        "dataset": spec,
        "dataset_sha256": fingerprint(items),
        "dataset_questions": len(items),
        "corpus_sha256": hashlib.sha256(json.dumps(check_corpus(), sort_keys=True).encode()).hexdigest(),
        "code_sha256": code_sha(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "settings": cfg,
        "packages": pkgs,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
