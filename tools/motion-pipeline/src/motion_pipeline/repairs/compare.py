"""Compare two builds of a pack sign by sign: QC, gap metric, engine collisions, contact and recognition.

    python -m motion_pipeline.repairs.compare --a PACK_A --b PACK_B --work DIR [--recognition]

Writes `DIR/compare.json` (aggregates, per-sign differences) and prints the aggregates. Recognition
renders both packs on the avatar with the same sign order and scores them with both recognizers;
paired changes are tested with an exact McNemar test.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

from . import engine, recognition
from .build import RECOGNIZERS, clip_paths, qc_row, read_clip, visible_kinds
from .config import RepairConfig
from .rules import CHANNELS


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(a: dict[str, bool], b: dict[str, bool]) -> dict[str, Any]:
    signs = sorted(set(a) & set(b))
    lost = [s for s in signs if a[s] and not b[s]]
    gained = [s for s in signs if b[s] and not a[s]]
    return {
        "n": len(signs),
        "a": sum(a[s] for s in signs),
        "b": sum(b[s] for s in signs),
        "lost": lost,
        "gained": gained,
        "p_mcnemar": round(mcnemar_exact(len(lost), len(gained)), 4),
    }


def compare(args: argparse.Namespace) -> dict[str, Any]:
    cfg = RepairConfig(engine_workers=args.engine_workers)
    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    paths = {"a": clip_paths(args.a), "b": clip_paths(args.b)}
    signs = sorted(set(paths["a"]) & set(paths["b"]))
    if args.signs:
        wanted = set(args.signs.read_text(encoding="utf-8").split())
        signs = [s for s in signs if s in wanted]

    def cached(name: str, compute: Any) -> Any:
        path = work / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        value = compute()
        path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
        return value

    qc = {
        k: cached(
            f"qc_{k}.json", lambda k=k: {s: qc_row(read_clip(paths[k][s]), cfg) for s in signs}
        )
        for k in ("a", "b")
    }
    eng = {
        k: cached(
            f"engine_{k}.json",
            lambda k=k: engine.measure_pack(getattr(args, k), signs, cfg, work / f"engine_{k}"),
        )
        for k in ("a", "b")
    }
    same = [s for s in signs if paths["a"][s].read_bytes() == paths["b"][s].read_bytes()]
    out: dict[str, Any] = {"signs": len(signs), "identical_clips": len(same)}
    for k in ("a", "b"):
        out[k] = {
            "pack": str(getattr(args, k)),
            "qc_failed": sum(not r["passed"] for r in qc[k].values()),
            "qc_warning_signs": sum(bool(r["codes"]) for r in qc[k].values()),
            "codes": {
                c: sum(c in r["codes"] for r in qc[k].values())
                for c in sorted({c for r in qc[k].values() for c in r["codes"]})
            },
            "gap_warnings": sum(r["gap_ms"] >= cfg.gap_warning_ms for r in qc[k].values()),
            "max_gap_ms": max(r["gap_ms"] for r in qc[k].values()),
            "visible_collisions": sorted(s for s in signs if visible_kinds(eng[k][s])),
        }
    # Contact: a channel near contact in either pack that differs by more than the lost-contact margin.
    contact_signs = (
        set(args.contact_signs.read_text(encoding="utf-8").split())
        if args.contact_signs
        else set(signs)
    )
    differs = []
    for s in sorted(contact_signs & set(signs)):
        for c in CHANNELS:
            va = eng["a"][s]["contact_min_m"][c]
            vb = eng["b"][s]["contact_min_m"][c]
            if va is None or vb is None:
                continue
            if min(va, vb) <= cfg.contact_near_m and abs(va - vb) > cfg.contact_lost_m:
                differs.append({"sign": s, "channel": c, "a_m": round(va, 4), "b_m": round(vb, 4)})
    out["contact_differences"] = differs
    out["contact_signs_checked"] = len(contact_signs & set(signs))
    gap_diff = [
        {"sign": s, "a_ms": qc["a"][s]["gap_ms"], "b_ms": qc["b"][s]["gap_ms"]}
        for s in signs
        if (qc["a"][s]["gap_ms"] >= cfg.gap_warning_ms)
        != (qc["b"][s]["gap_ms"] >= cfg.gap_warning_ms)
    ]
    out["gap_warning_differences"] = gap_diff

    if args.recognition:
        rec: dict[str, Any] = {}
        for k in ("a", "b"):
            recognition.render(
                getattr(args, k), signs, work / f"video_{k}", work / f"render_{k}.log"
            )
        for name, stem in RECOGNIZERS.items():
            model = args.recognizers / f"{stem}.onnx"
            labels = args.recognizers / f"{stem}_labels.json"
            scores = {
                k: recognition.evaluate(
                    work / f"video_{k}",
                    model,
                    labels,
                    args.holistic,
                    work / f"eval_{k}_{name}.json",
                    work / f"eval_{k}_{name}.log",
                )
                for k in ("a", "b")
            }
            rec[name] = {}
            for level in ("top1", "top5"):
                hits = {
                    k: {
                        s: bool(r.get(f"{level}_hit"))
                        for s, r in scores[k].items()
                        if "error" not in r
                    }
                    for k in ("a", "b")
                }
                rec[name][level] = paired(hits["a"], hits["b"])
        out["recognition"] = rec
    (work / "compare.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m motion_pipeline.repairs.compare")
    parser.add_argument("--a", type=Path, required=True, help="Reference pack (e.g. the live one).")
    parser.add_argument("--b", type=Path, required=True, help="Pack to compare (e.g. a rebuild).")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--signs", type=Path, default=None, help="Compare only these signs.")
    parser.add_argument("--contact-signs", type=Path, default=None)
    parser.add_argument("--recognition", action="store_true")
    parser.add_argument("--recognizers", type=Path, default=Path("../../datasets/models"))
    parser.add_argument(
        "--holistic", type=Path, default=Path("../../datasets/models/holistic_landmarker.task")
    )
    parser.add_argument("--engine-workers", type=int, default=4)
    args = parser.parse_args(argv)
    out = compare(args)
    brief = {k: v for k, v in out.items() if k not in ("contact_differences",)}
    brief["contact_differences"] = len(out["contact_differences"])
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
