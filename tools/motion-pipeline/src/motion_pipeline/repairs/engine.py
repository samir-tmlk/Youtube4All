"""Runs the extension's engine checks (packages/extension/scripts/pack-engine.mjs) from Python.

The checks play each clip through the real motion scheduler on the realistic avatar, so they need
Node.js and the repository's npm install. Work is split over several Node processes.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import RepairConfig

REPO_ROOT = Path(__file__).resolve().parents[5]
EXTENSION_DIR = REPO_ROOT / "packages" / "extension"
SCRIPT = EXTENSION_DIR / "scripts" / "pack-engine.mjs"


def engine_available() -> bool:
    """Node.js is installed and the npm install (with Vite) is found from the extension folder."""
    if shutil.which("node") is None:
        return False
    return any(
        (d / "node_modules" / "vite").is_dir() for d in [EXTENSION_DIR, *EXTENSION_DIR.parents]
    )


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is required for the engine checks (see docs/REPRODUCING.md)")
    return node


def _run(args: list[str], log: Path | None) -> None:
    log = log or Path(tempfile.mkstemp(suffix=".log")[1])
    with log.open("w", encoding="utf-8") as out:
        cmd = [_node(), str(SCRIPT), *args]
        done = subprocess.run(
            cmd, cwd=EXTENSION_DIR, stdout=out, stderr=subprocess.STDOUT, check=False
        )
    if done.returncode != 0:
        detail = log.read_text(encoding="utf-8")[-2000:]
        raise RuntimeError(f"pack-engine {args[0]} failed ({done.returncode}): {detail}")


def _shards(items: list[Any], n: int) -> list[list[Any]]:
    n = max(1, min(n, len(items)))
    return [items[i::n] for i in range(n)]


def measure_pack(pack_dir: Path, signs: list[str], cfg: RepairConfig, work: Path) -> dict[str, Any]:
    """The sign check and contact channels of each listed sign (see probe.ts)."""
    if not signs:
        return {}
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, shard in enumerate(_shards(sorted(signs), cfg.engine_workers)):
        signs_file = work / f"measure_{i}.txt"
        signs_file.write_text("\n".join(shard) + "\n", encoding="utf-8")
        out = work / f"measure_{i}.json"
        jobs.append(
            (
                ["measure", "--pack", str(pack_dir), "--signs", str(signs_file), "--out", str(out)],
                work / f"measure_{i}.log",
                out,
            )
        )
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(lambda j: _run(j[0], j[1]), jobs))
    merged: dict[str, Any] = {}
    for _, _, out in jobs:
        merged.update(json.loads(out.read_text(encoding="utf-8")))
    return dict(sorted(merged.items()))


def solve_jobs(jobs: list[dict[str, Any]], cfg: RepairConfig, work: Path) -> dict[str, Any]:
    """Solve each job (see solve.ts); every job writes its clip to its `out` path."""
    if not jobs:
        return {}
    work.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, shard in enumerate(_shards(jobs, cfg.engine_workers)):
        jobs_file = work / f"solve_{i}.json"
        jobs_file.write_text(json.dumps(shard, indent=1) + "\n", encoding="utf-8")
        report = work / f"solve_{i}.report.json"
        runs.append(
            (
                ["solve", "--jobs", str(jobs_file), "--report", str(report)],
                work / f"solve_{i}.log",
                report,
            )
        )
    with ThreadPoolExecutor(len(runs)) as pool:
        list(pool.map(lambda r: _run(r[0], r[1]), runs))
    merged: dict[str, Any] = {}
    for _, _, report in runs:
        merged.update(json.loads(report.read_text(encoding="utf-8")))
    return merged


def solve_job(
    sign: str,
    clip: Path,
    out: Path,
    bones: list[str],
    cfg: RepairConfig,
    *,
    ref: Path | None = None,
    targets: list[dict[str, Any]] | None = None,
    window: str = "overlap",
    max_deg: float | None = None,
) -> dict[str, Any]:
    """One solver job with the configured search settings."""
    job: dict[str, Any] = {
        "sign": sign,
        "clip": str(clip),
        "out": str(out),
        "bones": bones,
        "targets": targets or [],
        "cap_m": cfg.solve_cap_m,
        "window": window,
        "max_deg": cfg.solve_max_deg if max_deg is None else max_deg,
        "falloff_ms": cfg.solve_falloff_ms,
        "penalty": cfg.solve_penalty,
        "iterations": cfg.solve_iterations,
        "step_ms": cfg.solve_step_ms,
        "contact_band_m": cfg.contact_band_m,
    }
    if ref is not None:
        job["ref"] = str(ref)
    return job


def temporary_pack(clips: dict[str, Path], manifest: Path, root: Path) -> Path:
    """A pack folder with just these clips (for measuring candidates), under `root`."""
    pack = Path(tempfile.mkdtemp(dir=root))
    (pack / "clips").mkdir()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["signs"] = [
        {**s, "clip_path": f"clips/{s['sign_id']}.signclip.json"}
        for s in data["signs"]
        if s["sign_id"] in clips
    ]
    for sign, path in clips.items():
        shutil.copyfile(path, pack / "clips" / f"{sign}.signclip.json")
    (pack / "manifest.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    return pack
