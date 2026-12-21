"""`youtube4all-build-full-pack`: fetch the ASL Citizen pack, repair it and verify it, in one command.

Stages (each caches its results in the work folder, so a rerun continues where it stopped):
1. fetch: the unrepaired pack (`youtube4all-fetch-asl-citizen`), with the take each clip came from;
2. audit: biomechanical QC, the hand-tracking gap metric and the engine sign check of every clip;
3. quality repairs per sign, in this order: a long gap tries the reserved alternate takes, other
   gaps are reconstructed; too fast preparation or return is slowed down; a palm in the torso box
   gets a small upper-arm rotation;
4. collisions: every sign with a visible collision on the avatar gets smooth arm offsets; a sign
   the solver cannot clear tries the alternate takes;
5. contact: a repair that lost a contact or pushed a hand inside is solved back to contact;
6. reverts: rendered on the avatar and scored by the recognizers, a quality repair that loses
   recognition is dropped (collision repairs are kept);
7. output: the repaired pack, verified again, with a local report of every decision and of the
   environment it was built in.
Nothing of this goes into Git: the pack, the report and the work folder stay under datasets/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any

from sign_dsl import PackManifest, SignClip

from ..biomechanical_qc import measure_max_hand_gap_ms, validate_sign_clip
from ..importers.fetch_asl_citizen import (
    ASL_CITIZEN_ZIP_URL,
    fetch_and_build_asl_citizen_pack,
    parse_asl_citizen_csv,
    read_provenance,
)
from . import engine, recognition, rules
from .config import RepairConfig
from .gaps import reconstruct_gaps
from .takes import choose_take, eligible_takes, extract_takes, score_take
from .timing import ease_fast_transitions
from .torso import clear_torso, torso_collision_times

ASL_CITIZEN_LICENSE = "MS-RESEARCH-NONCOMMERCIAL"
RECOGNIZERS = {
    "asl_citizen_2301": "sign_recognizer_human_asl_citizen_2301",
    "gislr": "sign_recognizer_human_gislr",
}


# ---------------------------------------------------------------- clips and packs


def read_clip(path: Path) -> SignClip:
    return SignClip.model_validate_json(path.read_text(encoding="utf-8"))


def write_clip(clip: SignClip, path: Path) -> Path:
    """Compact JSON, as the importers write it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = clip.model_dump(mode="json", exclude_none=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def read_manifest(pack: Path) -> dict[str, Any]:
    return json.loads((pack / "manifest.json").read_text(encoding="utf-8"))


def clip_paths(pack: Path) -> dict[str, Path]:
    return {s["sign_id"]: pack / s["clip_path"] for s in read_manifest(pack)["signs"]}


def qc_row(clip: SignClip, cfg: RepairConfig) -> dict[str, Any]:
    report = validate_sign_clip(clip)
    codes = Counter(i.code for i in report.issues)
    return {
        "passed": report.passed,
        "codes": dict(sorted(codes.items())),
        "gap_ms": measure_max_hand_gap_ms(clip),
        "torso": bool(torso_collision_times(clip, cfg)),
    }


def visible_kinds(measurement: dict[str, Any]) -> list[str]:
    return [k for k, v in measurement["overlaps"].items() if v["visible_ms"] > 0]


def overlap_sides(measurement: dict[str, Any]) -> list[str]:
    sides = set()
    for kind in visible_kinds(measurement):
        parts = measurement["overlaps"][kind]["parts"]
        sides |= {s for s in ("right", "left") if re.search(rf"\b{s}\b", parts)}
    return [s for s in ("right", "left") if s in sides] or ["right", "left"]


def arm_bones(sides: list[str]) -> list[str]:
    return [f"{s}{b}" for s in sides for b in ("UpperArm", "LowerArm")]


def fingerprint(value: Any) -> str:
    """sha256 of a JSON value in which every path to an existing file counts by its content."""

    def norm(v: Any) -> Any:
        if isinstance(v, Path):
            return {"file": _sha256(v)} if v.is_file() else str(v)
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v

    return hashlib.sha256(json.dumps(norm(value), sort_keys=True).encode()).hexdigest()


def _engine_sources() -> str:
    """One hash of the engine code the checks run (a change invalidates cached engine results)."""
    roots = [
        engine.EXTENSION_DIR / "src" / "core",
        engine.EXTENSION_DIR / "scripts" / "pack-engine",
    ]
    files = sorted(p for r in roots if r.is_dir() for p in r.rglob("*.ts"))
    files.append(engine.EXTENSION_DIR / "tests" / "helpers" / "avatarBody.ts")
    return fingerprint([p for p in files if p.is_file()])


# ---------------------------------------------------------------- environment


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=engine.REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def environment(args: argparse.Namespace, models: dict[str, Path]) -> dict[str, Any]:
    node = shutil.which("node")
    node_version = (
        subprocess.run(
            [node, "--version"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if node
        else None
    )
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "tools", "packages")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "node": node_version,
        "packages": {
            d: _version(d)
            for d in (
                "mediapipe",
                "onnxruntime",
                "numpy",
                "opencv-python-headless",
                "opencv-python",
                "remotezip",
                "youtube4all-motion-pipeline",
                "youtube4all-sign-dsl",
            )
        },
        "fetch": {
            "max_width": args.max_width,
            "hand_backend": args.hand_backend,
            "candidates_per_sign": args.candidates_per_sign,
            "workers": args.workers,
            "limit": args.limit,
            "base_pack": str(args.base_pack) if args.base_pack else None,
        },
        "holistic_model_sha256": _sha256(args.model),
        "recognizers_sha256": {name: _sha256(path) for name, path in models.items()},
    }


ENGINE_SOURCES = _engine_sources()


# ---------------------------------------------------------------- stages


class Build:
    def __init__(self, args: argparse.Namespace, cfg: RepairConfig) -> None:
        self.args = args
        self.cfg = cfg
        self.work: Path = args.work_dir.resolve()
        self.base: Path = (args.base_pack or self.work / "base" / "asl-citizen-local").resolve()
        self.stage = self.work / "stage"
        self.decisions: dict[str, dict[str, Any]] = {}
        self.models = {
            name: args.recognizers / f"{stem}.onnx" for name, stem in RECOGNIZERS.items()
        }
        self.started = time.time()

    def log(self, message: str) -> None:
        print(f"[build-full-pack {time.time() - self.started:7.0f}s] {message}", flush=True)

    def json_cache(
        self, name: str, compute: Any, inputs: Any, outputs: list[Path] | None = None
    ) -> Any:
        """A stage result stored in the work folder, reused only while its inputs are unchanged.

        `inputs` is anything JSON-serialisable that determines the result (paths in it count by
        content; the repair config and the engine sources always count). `outputs` are files the
        stage writes, which must still exist for the stored result to be reused.
        """
        path = self.work / name
        key = fingerprint(
            {"inputs": inputs, "config": self.cfg.to_dict(), "engine": ENGINE_SOURCES}
        )
        if path.is_file() and all(p.is_file() for p in outputs or []):
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("key") == key:
                return stored["value"]
        value = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"key": key, "value": value}, indent=1, sort_keys=True)
        path.write_text(text + "\n", encoding="utf-8")
        return value

    # 1. fetch
    def fetch(self) -> None:
        if self.args.base_pack:
            self.log(f"using the unrepaired pack {self.base}")
            return
        self.log("fetching the unrepaired pack")
        fetch_and_build_asl_citizen_pack(
            output_pack_dir=self.base,
            cache_dir=self.args.cache_dir,
            model_path=self.args.model,
            merge_starter_dir=self.args.merge_starter,
            limit=self.args.limit,
            candidates_per_sign=self.args.candidates_per_sign,
            workers=self.args.workers,
            max_width=self.args.max_width,
            hand_backend=self.args.hand_backend,
        )

    # 2. audit
    def audit(self) -> None:
        self.paths = clip_paths(self.base)
        signs = sorted(self.paths)
        if self.args.signs:
            wanted = set(self.args.signs.read_text(encoding="utf-8").split())
            signs = [s for s in signs if s in wanted]
        self.signs = signs
        self.log(f"auditing {len(signs)} signs")
        clips = {s: self.paths[s] for s in signs}
        self.base_qc = self.json_cache(
            "audit/base_qc.json",
            lambda: {s: qc_row(read_clip(self.paths[s]), self.cfg) for s in signs},
            clips,
        )
        self.base_engine = self.json_cache(
            "audit/base_engine.json",
            lambda: engine.measure_pack(self.base, signs, self.cfg, self.work / "audit" / "engine"),
            clips,
        )

    # 3. quality repairs
    def quality(self) -> None:
        cfg = self.cfg
        train = self.args.cache_dir / "train.csv"
        self.train_members = (
            parse_asl_citizen_csv(train.read_text(encoding="utf-8")) if train.is_file() else {}
        )
        self.provenance = read_provenance(self.base)
        self.current: dict[str, Path] = {}
        want_takes: dict[str, list[tuple[int, str]]] = {}
        for sign in self.signs:
            d = self.decisions.setdefault(sign, {"steps": []})
            gap = self.base_qc[sign]["gap_ms"]
            if gap >= cfg.alternate_gap_ms and self.args.alternates:
                takes = self.eligible(sign)
                if takes:
                    want_takes[sign] = takes
                    d["wants_alternate"] = "gap"
        self.alternates = self.extract(want_takes)
        for sign in self.signs:
            d = self.decisions[sign]
            clip = read_clip(self.paths[sign])
            changed = False
            if d.get("wants_alternate"):
                take = self.choose(sign, clip, d)
                if take is not None:
                    clip, changed = take, True
            if measure_max_hand_gap_ms(clip) >= cfg.gap_warning_ms:
                clip, gaps = reconstruct_gaps(clip, cfg)
                if gaps:
                    d["steps"].append({"step": "reconstruct", "gaps": [g.to_dict() for g in gaps]})
                    changed = True
            clip, timing = ease_fast_transitions(clip, cfg)
            if timing:
                d["steps"].append({"step": "timing", **timing})
                changed = changed or bool(timing.get("applied"))
            clip, torso = clear_torso(clip, cfg)
            if torso:
                d["steps"].append({"step": "torso", "sides": torso})
                changed = True
            if changed:
                self.current[sign] = write_clip(
                    clip, self.stage / "quality" / f"{sign}.signclip.json"
                )

    def eligible(self, sign: str) -> list[tuple[int, str]]:
        members = self.train_members.get(sign) or self.train_members.get(sign.replace("_", ""))
        if not members:
            return []
        used = (self.provenance.get(sign) or {}).get("take")
        return eligible_takes(members, used, self.cfg)

    def extract(self, want: dict[str, list[tuple[int, str]]]) -> dict[str, dict[str, str]]:
        if not want:
            return {}
        self.log(f"extracting alternate takes for {len(want)} signs")
        return extract_takes(
            want,
            self.work / "alternates",
            model_path=self.args.model,
            cfg=self.cfg,
            workers=self.args.workers,
            zip_url=ASL_CITIZEN_ZIP_URL,
        )

    def choose(
        self,
        sign: str,
        original: SignClip,
        d: dict[str, Any],
        exclude_collisions: dict[str, Any] | None = None,
    ) -> SignClip | None:
        scores = []
        clips = {}
        index_of = {m: i for i, m in self.eligible(sign)}
        for member, path in sorted(self.alternates.get(sign, {}).items()):
            if path.startswith("error"):
                continue
            clip = read_clip(Path(path))
            score = score_take(clip, original, member, index_of.get(member, -1), self.cfg)
            if exclude_collisions is not None and visible_kinds(
                exclude_collisions.get(member, {"overlaps": {}})
            ):
                score = replace(score, viable=False, reasons=(*score.reasons, "visible collision"))
            scores.append(score)
            clips[member] = clip
        best = choose_take(scores)
        d["alternate_candidates"] = [s.to_dict() for s in scores]
        if best is None:
            return None
        d["steps"].append({"step": "alternate", "take": best.member, "take_index": best.index})
        d["alternate"] = best.member
        return clips[best.member]

    def state(self, sign: str) -> Path:
        return self.current.get(sign, self.paths[sign])

    def solve(self, name: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
        """Solve jobs once; reused while the clips, references and settings are unchanged."""
        inputs = [
            {**j, "clip": Path(j["clip"]), **({"ref": Path(j["ref"])} if "ref" in j else {})}
            for j in jobs
        ]
        return self.json_cache(
            f"solve/{name}.json",
            lambda: engine.solve_jobs(jobs, self.cfg, self.work / "solve" / name),
            inputs,
            outputs=[Path(j["out"]) for j in jobs],
        )

    def measured(self, name: str, clips: dict[str, Path]) -> dict[str, Any]:
        """Engine measurements of these clips, cached by their content."""
        return self.json_cache(f"engine/{name}.json", lambda: self.measure(clips, name), clips)

    def measure(self, clips: dict[str, Path], name: str) -> dict[str, Any]:
        if not clips:
            return {}
        pack = engine.temporary_pack(
            clips, self.base / "manifest.json", self.ensure(self.work / "tmp")
        )
        try:
            return engine.measure_pack(pack, sorted(clips), self.cfg, self.work / "engine" / name)
        finally:
            shutil.rmtree(pack, ignore_errors=True)

    @staticmethod
    def ensure(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path

    # 4. collisions
    def collisions(self) -> None:
        cfg = self.cfg
        changed = {s: self.current[s] for s in self.signs if s in self.current}
        self.after_quality = self.measured("after_quality", changed)
        state = {s: self.after_quality.get(s) or self.base_engine[s] for s in self.signs}
        colliding = [s for s in self.signs if visible_kinds(state[s])]
        self.log(f"{len(colliding)} signs with a visible collision")
        out_dir = self.ensure(self.stage / "clear")
        jobs = [
            engine.solve_job(
                s,
                self.state(s),
                out_dir / f"{s}.signclip.json",
                arm_bones(overlap_sides(state[s])),
                cfg,
            )
            for s in colliding
        ]
        report = self.solve("clear", jobs)
        solved = {s: out_dir / f"{s}.signclip.json" for s in colliding}
        check = self.measured("after_clear", solved)
        failed = []
        for s in colliding:
            d = self.decisions[s]
            entry = {"step": "clear", **report.get(s, {}), "visible_after": visible_kinds(check[s])}
            d["steps"].append(entry)
            if visible_kinds(check[s]):
                failed.append(s)
                d["collision_cleared"] = False
                continue
            d["collision_cleared"] = True
            self.current[s] = write_clip(read_clip(solved[s]), out_dir / f"{s}.signclip.json")
        # Second chance: both arms, with a wider limit, from the clip before the first solve.
        wide_dir = self.ensure(self.stage / "clear_wide")
        wide_jobs = [
            engine.solve_job(
                s,
                self.state(s),
                wide_dir / f"{s}.signclip.json",
                arm_bones(["right", "left"]),
                cfg,
                max_deg=cfg.retry_max_deg,
            )
            for s in failed
        ]
        if wide_jobs:
            self.log(f"{len(wide_jobs)} collisions solved again with both arms")
        wide_report = self.solve("clear_wide", wide_jobs)
        wide_solved = {j["sign"]: Path(j["out"]) for j in wide_jobs}
        wide_check = self.measured("after_clear_wide", wide_solved)
        still = []
        for s in failed:
            d = self.decisions[s]
            visible = visible_kinds(wide_check[s])
            d["steps"].append(
                {"step": "clear_wide", **wide_report.get(s, {}), "visible_after": visible}
            )
            if visible:
                still.append(s)
                continue
            d["collision_cleared"] = True
            self.current[s] = write_clip(read_clip(wide_solved[s]), wide_solved[s])
        failed = still
        # A collision the solver cannot clear tries the alternate takes, which must play without one.
        retry = {
            s: t
            for s in failed
            if self.args.alternates
            and not self.decisions[s].get("alternate")
            and (t := self.eligible(s))
        }
        if retry:
            self.alternates.update(self.extract(retry))
            candidates = {}
            for s, takes in retry.items():
                for i, m in takes:
                    path = self.alternates.get(s, {}).get(m)
                    if path and not path.startswith("error"):
                        candidates[f"{s}.{i}"] = Path(path)
            measured = self.json_cache(
                "engine/alternates.json", lambda: self.measure_candidates(candidates), candidates
            )
            for s in retry:
                d = self.decisions[s]
                by_member = {
                    m: measured.get(f"{s}.{i}", {"overlaps": {}}) for i, m in self.eligible(s)
                }
                take = self.choose(s, read_clip(self.paths[s]), d, exclude_collisions=by_member)
                if take is not None:
                    d["collision_cleared"] = True
                    self.current[s] = write_clip(take, self.stage / "clear" / f"{s}.signclip.json")

    def measure_candidates(self, candidates: dict[str, Path]) -> dict[str, Any]:
        """Measures takes under their own names (`SIGN.index`) in a throwaway pack."""
        root = Path(self.ensure(self.work / "tmp")) / "candidates"
        shutil.rmtree(root, ignore_errors=True)
        (root / "clips").mkdir(parents=True)
        signs = []
        for name, path in sorted(candidates.items()):
            clip = read_clip(path).model_copy(update={"sign_id": name})
            write_clip(clip, root / "clips" / f"{name}.signclip.json")
            signs.append(
                {
                    "sign_id": name,
                    "gloss": name,
                    "aliases": [],
                    "tags": [],
                    "duration_ms": clip.duration_ms,
                    "clip_path": f"clips/{name}.signclip.json",
                }
            )
        (root / "manifest.json").write_text(json.dumps({"signs": signs}) + "\n", encoding="utf-8")
        try:
            return engine.measure_pack(
                root, sorted(candidates), self.cfg, self.work / "engine" / "alternates"
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    # 5. contact
    def contact(self) -> None:
        cfg = self.cfg
        geometric = [
            s
            for s in self.signs
            if s in self.current
            and any(st["step"] != "alternate" for st in self.decisions[s]["steps"])
        ]
        now = self.measured("before_contact", {s: self.current[s] for s in geometric})
        refs: dict[str, Path] = {}
        jobs = []
        out_dir = self.ensure(self.stage / "contact")
        ref_dir = self.ensure(self.stage / "reference")
        for s in geometric:
            d = self.decisions[s]
            if d.get("alternate"):
                take = next(Path(p) for m, p in self.alternates[s].items() if m == d["alternate"])
                ref_path = write_clip(read_clip(take), ref_dir / f"{s}.signclip.json")
                ref = self.measure_reference(s, ref_path)
            else:
                ref_path = self.paths[s]
                ref = self.base_engine[s]
            targets = rules.contact_targets(ref["contact_min_m"], now[s]["contact_min_m"], cfg)
            if not targets:
                continue
            refs[s] = ref_path
            d["contact_targets"] = targets
            jobs.append(
                engine.solve_job(
                    s,
                    self.current[s],
                    out_dir / f"{s}.signclip.json",
                    rules.solve_bones(targets),
                    cfg,
                    ref=ref_path,
                    targets=[{k: t[k] for k in ("channel", "lo", "hi")} for t in targets],
                    window="targets",
                )
            )
        self.log(f"{len(jobs)} signs lost a contact")
        report = self.solve("contact", jobs)
        solved = {j["sign"]: Path(j["out"]) for j in jobs}
        check = self.measured("after_contact", solved)
        for job in jobs:
            s = job["sign"]
            d = self.decisions[s]
            before_err = self.target_error(now[s], d["contact_targets"])
            after_err = self.target_error(check[s], d["contact_targets"])
            keep = not visible_kinds(check[s]) and after_err < before_err
            d["steps"].append(
                {
                    "step": "contact",
                    **report.get(s, {}),
                    "kept": keep,
                    "error_before_m": round(before_err, 4),
                    "error_after_m": round(after_err, 4),
                    "after_m": {
                        t["channel"]: check[s]["contact_min_m"][t["channel"]]
                        for t in d["contact_targets"]
                    },
                }
            )
            if keep:
                self.current[s] = write_clip(read_clip(solved[s]), out_dir / f"{s}.signclip.json")

    def measure_reference(self, sign: str, path: Path) -> dict[str, Any]:
        return self.measured(f"reference_{sign}", {sign: path})[sign]

    @staticmethod
    def target_error(measurement: dict[str, Any], targets: list[dict[str, Any]]) -> float:
        err = 0.0
        for t in targets:
            v = measurement["contact_min_m"][t["channel"]]
            err += max(0.0, v - t["hi"]) + max(0.0, t["lo"] - v)
        return err

    # 6. reverts
    def reverts(self) -> None:
        changed = sorted(s for s in self.current if s in self.signs)
        quality = [
            s
            for s in changed
            if any(
                st["step"] in ("alternate", "reconstruct", "timing", "torso")
                for st in self.decisions[s]["steps"]
            )
        ]
        if not self.args.recognition or not quality:
            for s in changed:
                self.decisions[s]["kept"] = True
            return
        missing = [p for p in [*self.models.values(), self.args.model] if not p.is_file()]
        if missing:
            raise RuntimeError(
                f"recognition needs {missing}; pass --no-recognition to skip the revert rule"
            )
        # The fallback of a sign is its unrepaired clip with only the collision repair, if it needs one.
        fallback = self.fallbacks(quality)
        rec = self.work / "recognition"
        full_pack = engine.temporary_pack(
            {s: self.current[s] for s in quality},
            self.base / "manifest.json",
            self.ensure(self.work / "tmp"),
        )
        fallback_pack = engine.temporary_pack(
            fallback, self.base / "manifest.json", self.ensure(self.work / "tmp")
        )
        try:
            self.log(f"rendering {len(quality)} signs twice for the revert rule")
            recognition.render(
                full_pack, quality, rec / "video_repaired", rec / "render_repaired.log"
            )
            recognition.render(
                fallback_pack, quality, rec / "video_fallback", rec / "render_fallback.log"
            )
        finally:
            shutil.rmtree(full_pack, ignore_errors=True)
            shutil.rmtree(fallback_pack, ignore_errors=True)
        scores: dict[str, dict[str, dict[str, Any]]] = {}
        for version in ("repaired", "fallback"):
            for name, model in self.models.items():
                labels = model.with_name(model.stem + "_labels.json")
                scores[f"{version}:{name}"] = recognition.evaluate(
                    rec / f"video_{version}",
                    model,
                    labels,
                    self.args.model,
                    rec / f"eval_{version}_{name}.json",
                    rec / f"eval_{version}_{name}.log",
                )
        for s in changed:
            d = self.decisions[s]
            if s not in quality:
                d["kept"] = True
                continue
            before = {n: scores[f"fallback:{n}"].get(s) for n in self.models}
            after = {n: scores[f"repaired:{n}"].get(s) for n in self.models}
            lost, gained = rules.recognition_change(before, after)
            fixed = self.fixed(s)
            keep = rules.keep_repair(fixed, lost, gained)
            d["recognition"] = {"lost": lost, "gained": gained, "fixed": fixed}
            d["kept"] = keep
            if not keep:
                if s in self.fallback_clips:
                    self.current[s] = self.fallback_clips[s]
                else:
                    del self.current[s]

    def fixed(self, sign: str) -> bool:
        clip = read_clip(self.current[sign])
        d = self.decisions[sign]
        steps = {st["step"] for st in d["steps"]}
        ok = True
        if steps & {"alternate", "reconstruct"}:
            ok &= measure_max_hand_gap_ms(clip) < self.cfg.gap_warning_ms
        if "torso" in steps:
            ok &= not torso_collision_times(clip, self.cfg)
        if "clear" in steps:
            ok &= bool(d.get("collision_cleared"))
        return ok

    def fallbacks(self, quality: list[str]) -> dict[str, Path]:
        """The unrepaired clip, or for a sign that collided before any repair, that clip with the collision cleared."""
        self.fallback_clips: dict[str, Path] = {}
        need = [s for s in quality if visible_kinds(self.base_engine[s])]
        out_dir = self.ensure(self.stage / "fallback")
        jobs = [
            engine.solve_job(
                s,
                self.paths[s],
                out_dir / f"{s}.signclip.json",
                arm_bones(overlap_sides(self.base_engine[s])),
                self.cfg,
            )
            for s in need
        ]
        self.solve("fallback", jobs)
        check = self.measured("fallback", {s: out_dir / f"{s}.signclip.json" for s in need})
        out = {s: self.paths[s] for s in quality}
        for s in need:
            if not visible_kinds(check[s]):
                out[s] = self.fallback_clips[s] = out_dir / f"{s}.signclip.json"
        return out

    # 7. output
    def output(self) -> None:
        out: Path = self.args.output_pack.resolve()
        if out.exists():
            if not self.args.overwrite:
                raise RuntimeError(f"{out} exists; pass --overwrite to replace it")
            shutil.rmtree(out)
        shutil.copytree(self.base, out, ignore=shutil.ignore_patterns("provenance.json"))
        manifest = read_manifest(self.base)
        for entry in manifest["signs"]:
            s = entry["sign_id"]
            if s not in self.current:
                continue
            clip = read_clip(self.current[s])
            original = read_clip(self.paths[s])
            write_clip(clip, out / entry["clip_path"])
            entry["duration_ms"] = clip.duration_ms
            if clip.license == ASL_CITIZEN_LICENSE and original.license != ASL_CITIZEN_LICENSE:
                entry["tags"] = ["asl-citizen" if t == "popsign" else t for t in entry["tags"]]
        PackManifest.model_validate(manifest)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.log(f"wrote {out} ({len(self.current)} repaired clips)")
        final_qc = {
            s: qc_row(read_clip(p), self.cfg) for s, p in clip_paths(out).items() if s in self.signs
        }
        final_engine = engine.measure_pack(
            out, self.signs, self.cfg, self.work / "engine" / "final"
        )
        summary = {
            "signs": len(self.signs),
            "repaired": len(self.current),
            "steps": dict(
                Counter(st["step"] for s in self.current for st in self.decisions[s]["steps"])
            ),
            "reverted": sorted(s for s, d in self.decisions.items() if d.get("kept") is False),
            "qc_failed": sorted(s for s, r in final_qc.items() if not r["passed"]),
            "gap_warnings": sum(r["gap_ms"] >= self.cfg.gap_warning_ms for r in final_qc.values()),
            "torso_warnings": sum(r["torso"] for r in final_qc.values()),
            "visible_collisions": sorted(s for s, m in final_engine.items() if visible_kinds(m)),
            "before": {
                "gap_warnings": sum(
                    r["gap_ms"] >= self.cfg.gap_warning_ms for r in self.base_qc.values()
                ),
                "torso_warnings": sum(r["torso"] for r in self.base_qc.values()),
                "visible_collisions": sum(
                    bool(visible_kinds(m)) for m in self.base_engine.values()
                ),
            },
        }
        report = {
            "summary": summary,
            "config": self.cfg.to_dict(),
            "environment": environment(self.args, self.models),
            "output_pack": str(out),
            "seconds": round(time.time() - self.started),
            "decisions": {
                s: d
                for s, d in sorted(self.decisions.items())
                if d["steps"] or d.get("wants_alternate")
            },
        }
        (self.work / "report.json").write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8"
        )
        (self.work / "final_engine.json").write_text(
            json.dumps(final_engine, indent=1) + "\n", encoding="utf-8"
        )
        (self.work / "final_qc.json").write_text(
            json.dumps(final_qc, indent=1) + "\n", encoding="utf-8"
        )
        with (self.work / "repairs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "sign_id",
                    "steps",
                    "alternate",
                    "kept",
                    "gap_ms_before",
                    "gap_ms_after",
                    "visible_before",
                    "visible_after",
                ]
            )
            for s in sorted(self.decisions):
                d = self.decisions[s]
                if not d["steps"]:
                    continue
                w.writerow(
                    [
                        s,
                        "+".join(st["step"] for st in d["steps"]),
                        d.get("alternate", ""),
                        d.get("kept", ""),
                        self.base_qc[s]["gap_ms"],
                        final_qc[s]["gap_ms"],
                        "+".join(visible_kinds(self.base_engine[s])),
                        "+".join(visible_kinds(final_engine[s])),
                    ]
                )
        self.log(json.dumps(summary))

    def run(self) -> int:
        self.fetch()
        self.audit()
        self.quality()
        self.collisions()
        self.contact()
        self.reverts()
        self.output()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="youtube4all-build-full-pack",
        description="Fetch, repair and verify the local 2,349-sign ASL pack (ASL Citizen + starter).",
    )
    parser.add_argument(
        "--accept-noncommercial-license",
        action="store_true",
        help="Confirm non-commercial research use of ASL Citizen (Microsoft Research License Terms).",
    )
    parser.add_argument(
        "--output-pack", type=Path, default=Path("../../datasets/packs/asl-citizen-local")
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output pack.")
    parser.add_argument("--work-dir", type=Path, default=Path("../../datasets/build-full-pack"))
    parser.add_argument(
        "--base-pack",
        type=Path,
        default=None,
        help="Use an unrepaired pack built by youtube4all-fetch-asl-citizen instead of fetching.",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("../../datasets/asl-citizen"))
    parser.add_argument(
        "--model", type=Path, default=Path("../../datasets/models/holistic_landmarker.task")
    )
    parser.add_argument("--merge-starter", type=Path, default=Path("../../packs/asl-starter"))
    parser.add_argument(
        "--recognizers",
        type=Path,
        default=Path("../../datasets/models"),
        help="Folder with the two recognizers of the GitHub release (models-v2.0).",
    )
    parser.add_argument(
        "--no-recognition",
        dest="recognition",
        action="store_false",
        help="Skip the revert rule (no rendering, no recognizers).",
    )
    parser.add_argument(
        "--no-alternates",
        dest="alternates",
        action="store_false",
        help="Never use alternate takes.",
    )
    parser.add_argument(
        "--signs",
        type=Path,
        default=None,
        help="Repair only the signs listed in this file (for trials).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--candidates-per-sign", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--engine-workers", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--hand-backend", choices=("mediapipe", "wilor"), default="mediapipe")
    args = parser.parse_args(argv)
    if not args.accept_noncommercial_license:
        print(
            "ERROR: ASL Citizen is licensed by Microsoft Research for NON-COMMERCIAL research/educational use only.\n"
            "Re-run with --accept-noncommercial-license to acknowledge these terms and build inside datasets/.",
            file=sys.stderr,
        )
        return 2
    cfg = RepairConfig(engine_workers=args.engine_workers)
    return Build(args, cfg).run()


if __name__ == "__main__":
    raise SystemExit(main())
