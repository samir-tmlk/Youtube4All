"""Automated Language Pack QC & X-17 Thumb-Fix Quantitative Ablation using ONNX Sign Recognizer.

Runs CPU ONNX inference (`onnxruntime` + pure NumPy VRM 1.0 FK — zero PyTorch required)
over every `.signclip.json` in a target language pack and produces:
  1. Overall Top-1, Top-5, and mean target-class confidence on overlapping vocabulary.
  2. Breakdown by clip source (PopSign mocap vs procedural vs other).
  3. Prioritized lowest-confidence / misclassified clips list for take re-selection.
  4. Top confusion pairs (handshape/trajectory near-neighbors).
  5. Optional X-17 quantitative ablation comparing `git show <rev>:packs/asl-starter/clips/...`
     (pre-X-17 inverted thumbs) vs `HEAD` (fixed 3-bone thumb solver) on the exact same clips.
  6. Clean Markdown + JSON summary reports under `evals/`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sign_dsl import PackManifest, SignClip

from motion_pipeline.recognition.onnx_infer import OnnxSignRecognizer
from motion_pipeline.recognition.prepare_gislr_fk import normalize_gislr_sign_id


@dataclass(frozen=True)
class ClipEvalResult:
    """Recognition result for a single `.signclip.json` clip."""

    sign_id: str
    canonical_label: str
    source: str
    duration_ms: int
    in_vocab: bool
    top1_pred: str
    top1_conf: float
    target_conf: float | None
    top1_hit: bool | None
    top5_hit: bool | None
    top5_preds: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class AggregateMetrics:
    count: int
    top1_acc: float
    top5_acc: float
    mean_target_conf: float
    top1_ci95: tuple[float, float] = (0.0, 0.0)
    top5_ci95: tuple[float, float] = (0.0, 0.0)


def wilson_ci95(hits: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low, high)` for binomial proportion `hits / n`."""
    if n <= 0:
        return (0.0, 0.0)
    p = hits / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _aggregate(results: list[ClipEvalResult]) -> AggregateMetrics:
    in_vocab = [r for r in results if r.in_vocab and r.target_conf is not None]
    n = len(in_vocab)
    if n == 0:
        return AggregateMetrics(count=0, top1_acc=0.0, top5_acc=0.0, mean_target_conf=0.0)
    top1_hits = sum(1 for r in in_vocab if r.top1_hit)
    top5_hits = sum(1 for r in in_vocab if r.top5_hit)
    top1 = top1_hits / n
    top5 = top5_hits / n
    mean_conf = sum(r.target_conf or 0.0 for r in in_vocab) / n
    return AggregateMetrics(
        count=n,
        top1_acc=round(top1, 4),
        top5_acc=round(top5, 4),
        mean_target_conf=round(mean_conf, 4),
        top1_ci95=wilson_ci95(top1_hits, n),
        top5_ci95=wilson_ci95(top5_hits, n),
    )


def evaluate_single_clip(
    clip: SignClip,
    recognizer: OnnxSignRecognizer,
    *,
    top_k: int = 5,
) -> ClipEvalResult:
    """Classify a single VRM 1.0 `SignClip` against the ONNX sign recognizer."""
    canonical = normalize_gislr_sign_id(clip.sign_id)
    pred = recognizer.predict_clip(clip, top_k=top_k)

    in_vocab = canonical in recognizer.label_to_idx
    if in_vocab:
        target_idx = recognizer.label_to_idx[canonical]
        target_conf = float(pred.probabilities[target_idx])
        top1_hit = pred.top1_label == canonical
        top5_hit = any(lbl == canonical for lbl, _ in pred.topk)
    else:
        target_conf = None
        top1_hit = None
        top5_hit = None

    return ClipEvalResult(
        sign_id=clip.sign_id,
        canonical_label=canonical,
        source=clip.source,
        duration_ms=clip.duration_ms,
        in_vocab=in_vocab,
        top1_pred=pred.top1_label,
        top1_conf=round(pred.top1_confidence, 4),
        target_conf=round(target_conf, 4) if target_conf is not None else None,
        top1_hit=top1_hit,
        top5_hit=top5_hit,
        top5_preds=tuple((lbl, round(p, 4)) for lbl, p in pred.topk),
    )


def evaluate_pack(
    pack_dir: Path,
    recognizer: OnnxSignRecognizer,
    *,
    top_k: int = 5,
    required_tag: str | None = None,
) -> dict[str, Any]:
    """Evaluate `.signclip.json` files in a language pack directory (optionally filtered by tag)."""
    manifest_path = pack_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = PackManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
        clip_paths = [
            (entry.sign_id, pack_dir / entry.clip_path)
            for entry in manifest.signs
            if required_tag is None or required_tag in entry.tags
        ]
        pack_id = manifest.pack_id
    else:
        clips_dir = pack_dir / "clips"
        clip_paths = [
            (p.name.replace(".signclip.json", ""), p)
            for p in sorted(clips_dir.glob("*.signclip.json"))
        ]
        pack_id = pack_dir.name

    results: list[ClipEvalResult] = []
    for _sign_id, clip_path in clip_paths:
        if not clip_path.is_file():
            continue
        clip = SignClip.model_validate(json.loads(clip_path.read_text(encoding="utf-8")))
        results.append(evaluate_single_clip(clip, recognizer, top_k=top_k))

    overall = _aggregate(results)

    by_source_buckets: dict[str, list[ClipEvalResult]] = defaultdict(list)
    for r in results:
        by_source_buckets[r.source].append(r)
    by_source = {src: asdict(_aggregate(items)) for src, items in sorted(by_source_buckets.items())}

    in_vocab_results = [r for r in results if r.in_vocab and r.target_conf is not None]
    lowest_conf = sorted(in_vocab_results, key=lambda r: (r.target_conf or 0.0, r.sign_id))
    misclassified = [r for r in lowest_conf if not r.top1_hit]

    confusion_counter: Counter[tuple[str, str]] = Counter()
    for r in misclassified:
        confusion_counter[(r.canonical_label, r.top1_pred)] += 1
    top_confusions = [
        {"true_sign": true_s, "predicted_sign": pred_s, "count": cnt}
        for (true_s, pred_s), cnt in confusion_counter.most_common(25)
    ]

    return {
        "pack_id": pack_id,
        "pack_dir": str(pack_dir),
        "total_clips": len(results),
        "in_vocab_clips": overall.count,
        "out_of_vocab_clips": len(results) - overall.count,
        "overall": asdict(overall),
        "by_source": by_source,
        "lowest_confidence_clips": [asdict(r) for r in lowest_conf[:30]],
        "misclassified_clips": [asdict(r) for r in misclassified],
        "top_confusion_pairs": top_confusions,
        "all_results": [asdict(r) for r in results],
    }


def _git_show_clip(repo_root: Path, git_rev: str, rel_clip_path: str) -> SignClip | None:
    """Load a historical `.signclip.json` from a git commit without modifying the working tree."""
    try:
        proc = subprocess.run(
            ["git", "show", f"{git_rev}:{rel_clip_path}"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return SignClip.model_validate(json.loads(proc.stdout))
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError):
        return None


def run_x17_thumb_ablation(
    *,
    repo_root: Path,
    pack_rel_dir: str,
    baseline_rev: str,
    after_rev: str | None = "6b30e84",
    recognizer: OnnxSignRecognizer,
    only_mocap: bool = True,
) -> dict[str, Any]:
    """Compare recognizer accuracy on exact same clips before (`baseline_rev`) vs after (`after_rev`).

    Pinning `after_rev` (default `6b30e84`, the exact X-17 thumb-fix commit) isolates the
    3-bone thumb fix cleanly instead of conflating it with later retargeting upgrades in `HEAD`.
    Pass `after_rev=None` or `after_rev=""` to compare against the current working tree.
    """
    pack_dir = repo_root / pack_rel_dir
    clips_dir = pack_dir / "clips"
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Pack clips directory not found: {clips_dir}")

    pinned_after = (after_rev or "").strip() or None
    before_results: list[ClipEvalResult] = []
    after_results: list[ClipEvalResult] = []
    paired_deltas: list[dict[str, Any]] = []

    for clip_path in sorted(clips_dir.glob("*.signclip.json")):
        rel_path = f"{pack_rel_dir.rstrip('/')}/clips/{clip_path.name}"
        if pinned_after is not None:
            after_clip = _git_show_clip(repo_root, pinned_after, rel_path)
            if after_clip is None:
                continue
        else:
            after_clip = SignClip.model_validate(json.loads(clip_path.read_text(encoding="utf-8")))
        if only_mocap and after_clip.source != "mocap_mediapipe":
            continue

        canonical = normalize_gislr_sign_id(after_clip.sign_id)
        if canonical not in recognizer.label_to_idx:
            continue

        before_clip = _git_show_clip(repo_root, baseline_rev, rel_path)
        if before_clip is None:
            continue

        res_before = evaluate_single_clip(before_clip, recognizer)
        res_after = evaluate_single_clip(after_clip, recognizer)
        before_results.append(res_before)
        after_results.append(res_after)

        b_conf = res_before.target_conf or 0.0
        a_conf = res_after.target_conf or 0.0
        paired_deltas.append(
            {
                "sign_id": after_clip.sign_id,
                "before_top1": res_before.top1_pred,
                "after_top1": res_after.top1_pred,
                "before_hit": bool(res_before.top1_hit),
                "after_hit": bool(res_after.top1_hit),
                "before_conf": round(b_conf, 4),
                "after_conf": round(a_conf, 4),
                "delta_conf": round(a_conf - b_conf, 4),
            }
        )

    before_agg = _aggregate(before_results)
    after_agg = _aggregate(after_results)
    flipped_right = sum(1 for d in paired_deltas if (not d["before_hit"]) and d["after_hit"])
    flipped_wrong = sum(1 for d in paired_deltas if d["before_hit"] and (not d["after_hit"]))

    top_gains = sorted(paired_deltas, key=lambda d: d["delta_conf"], reverse=True)[:15]
    top_drops = sorted(paired_deltas, key=lambda d: d["delta_conf"])[:10]

    return {
        "baseline_rev": baseline_rev,
        "after_rev": pinned_after or "HEAD",
        "pack_rel_dir": pack_rel_dir,
        "paired_clips": len(paired_deltas),
        "before": asdict(before_agg),
        "after": asdict(after_agg),
        "delta": {
            "top1_pp": round((after_agg.top1_acc - before_agg.top1_acc) * 100.0, 2),
            "top5_pp": round((after_agg.top5_acc - before_agg.top5_acc) * 100.0, 2),
            "mean_target_conf": round(after_agg.mean_target_conf - before_agg.mean_target_conf, 4),
            "flipped_wrong_to_right": flipped_right,
            "flipped_right_to_wrong": flipped_wrong,
        },
        "top_gains": top_gains,
        "top_drops": top_drops,
    }


def render_pack_report_markdown(
    pack_report: dict[str, Any],
    *,
    x17_ablation: dict[str, Any] | None = None,
    recognizer_meta: dict[str, Any] | None = None,
    evaluation_scope: str = "in_distribution_qc",
) -> str:
    """Render a clean GitHub-Flavored Markdown report clearly separating unseen-signer vs pack QC (X-25)."""
    ov = pack_report["overall"]
    scope_label = (
        "Cross-Dataset Generalization (ASL Citizen shared vocab, unseen dataset)"
        if evaluation_scope == "cross_dataset"
        else "In-Distribution Pack Readability QC (not an unseen-signer generalization score)"
    )
    lines: list[str] = [
        f"# Sign Recognition Evaluation Report — `{pack_report['pack_id']}`",
        "",
        f"> **Evaluation scope:** {scope_label}.",
    ]
    if evaluation_scope != "cross_dataset":
        lines.append(
            "> The 249 `asl-starter` PopSign clips come from the same GISLR recording pool used during "
            "training; treat the **Signer-Disjoint Test Split** (or rendered `--view webcam` avatar "
            "videos evaluated by a human-trained model) as the headline generalization metric, and "
            "direct `.signclip.json` FK scores as an offline readability QC check."
        )
    lines.append("")

    if recognizer_meta and "metrics" in recognizer_meta:
        m = recognizer_meta["metrics"]
        test_top1 = float(m.get("test_top1", 0.0) or 0.0)
        test_top5 = float(m.get("test_top5", 0.0) or 0.0)
        val_top1 = float(m.get("best_val_top1", m.get("val_top1", 0.0)) or 0.0)
        val_top5 = float(m.get("best_val_top5", m.get("val_top5", 0.0)) or 0.0)
        metric_rows: list[str] = []
        if test_top1 > 0.0 or test_top5 > 0.0:
            metric_rows.append(
                f"| **Unseen-Signer Test Top-1 Accuracy** | **{test_top1 * 100:.2f}%** |"
            )
            metric_rows.append(
                f"| **Unseen-Signer Test Top-5 Accuracy** | **{test_top5 * 100:.2f}%** |"
            )
        elif val_top1 > 0.0 or val_top5 > 0.0:
            metric_rows.append(
                f"| **Unseen-Signer Val Top-1 Accuracy** | **{val_top1 * 100:.2f}%** |"
            )
            metric_rows.append(
                f"| **Unseen-Signer Val Top-5 Accuracy** | **{val_top5 * 100:.2f}%** |"
            )
        if m.get("onnx_size_mb"):
            metric_rows.append(f"| ONNX Model Size | {m.get('onnx_size_mb', 0.0):.2f} MB |")
        if m.get("onnx_cpu_latency_ms"):
            metric_rows.append(
                f"| ONNX CPU Inference Latency | {m.get('onnx_cpu_latency_ms', 0.0):.2f} ms/clip |"
            )
        if metric_rows:
            lines.extend(
                [
                    "## 1. Recognizer Reference Metrics",
                    "",
                    "| Metric | Value |",
                    "| :--- | :--- |",
                    *metric_rows,
                    "",
                ]
            )

    t1_ci = ov.get("top1_ci95", [0.0, 0.0])
    t5_ci = ov.get("top5_ci95", [0.0, 0.0])
    lines.extend(
        [
            "## 2. Pack Readability QC Summary (Direct VRM FK Joints)"
            if evaluation_scope != "cross_dataset"
            else "## 2. Cross-Dataset Shared-Vocabulary Generalization (Direct VRM FK Joints)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Pack ID | `{pack_report['pack_id']}` |",
            "| Input Modality | Direct VRM 1.0 FK 3D joints from `.signclip.json` (not rendered `.mp4` videos; use `--view webcam` rendered videos as headline avatar score) |",
            f"| Total Clips Evaluated | {pack_report['total_clips']} |",
            f"| Overlapping Recognizer Vocab Clips | {pack_report['in_vocab_clips']} |",
            f"| Out-of-Vocab Clips | {pack_report['out_of_vocab_clips']} |",
            f"| Pack QC Top-1 Accuracy | **{ov['top1_acc'] * 100:.2f}%** (95% Wilson CI: {t1_ci[0] * 100:.1f}%–{t1_ci[1] * 100:.1f}%) |",
            f"| Pack QC Top-5 Accuracy | **{ov['top5_acc'] * 100:.2f}%** (95% Wilson CI: {t5_ci[0] * 100:.1f}%–{t5_ci[1] * 100:.1f}%) |",
            f"| Mean Target Confidence | **{ov['mean_target_conf']:.4f}** |",
        ]
    )

    lines.extend(
        [
            "",
            "## 3. Breakdown by Clip Source (Mocap vs Procedural)",
            "",
            "| Clip Source | In-Vocab Clips | Top-1 Accuracy | Top-5 Accuracy | Mean Target Conf |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for src, stats in pack_report["by_source"].items():
        lines.append(
            f"| `{src}` | {stats['count']} | {stats['top1_acc'] * 100:.2f}% | "
            f"{stats['top5_acc'] * 100:.2f}% | {stats['mean_target_conf']:.4f} |"
        )

    if x17_ablation is not None and int(x17_ablation.get("paired_clips", 0)) > 0:
        b = x17_ablation["before"]
        a = x17_ablation["after"]
        d = x17_ablation["delta"]
        after_rev_label = x17_ablation.get("after_rev", "HEAD")
        lines.extend(
            [
                "",
                f"## 4. `X-17` 3-Bone Thumb-Fix QC Consistency Check (`{x17_ablation['baseline_rev']}` vs `{after_rev_label}`)",
                "",
                (
                    f"Evaluated on the **exact same {x17_ablation['paired_clips']} overlapping PopSign mocap clips**."
                ),
                "",
                "| Metric | Before `X-17` (Inverted Thumbs) | After `X-17` (Fixed 3-Bone Thumb) | Delta |",
                "| :--- | :---: | :---: | :---: |",
                f"| Top-1 Accuracy | {b['top1_acc'] * 100:.2f}% | **{a['top1_acc'] * 100:.2f}%** | **{d['top1_pp']:+.2f} pp** |",
                f"| Top-5 Accuracy | {b['top5_acc'] * 100:.2f}% | **{a['top5_acc'] * 100:.2f}%** | **{d['top5_pp']:+.2f} pp** |",
                f"| Mean Target Confidence | {b['mean_target_conf']:.4f} | **{a['mean_target_conf']:.4f}** | **{d['mean_target_conf']:+.4f}** |",
                f"| Flipped Wrong -> Right / Right -> Wrong | — | — | **+{d['flipped_wrong_to_right']} / -{d['flipped_right_to_wrong']}** |",
                "",
                "### Top Confidence Gains After `X-17`",
                "",
                "| Sign ID | Before Pred (Conf) | After Pred (Conf) | Target Conf Delta |",
                "| :--- | :--- | :--- | :---: |",
            ]
        )
        for item in x17_ablation["top_gains"][:10]:
            lines.append(
                f"| `{item['sign_id']}` | `{item['before_top1']}` ({item['before_conf']:.3f}) | "
                f"`{item['after_top1']}` ({item['after_conf']:.3f}) | {item['delta_conf']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Lowest-Confidence & Misclassified Clips (Take Re-Selection Queue)",
            "",
            "| Sign ID | Source | Target Conf | Top-1 Pred (Conf) | Top-5 Hit |",
            "| :--- | :--- | :---: | :--- | :---: |",
        ]
    )
    for item in pack_report["lowest_confidence_clips"][:20]:
        lines.append(
            f"| `{item['sign_id']}` | `{item['source']}` | {item['target_conf']:.4f} | "
            f"`{item['top1_pred']}` ({item['top1_conf']:.3f}) | {'Yes' if item['top5_hit'] else 'No'} |"
        )

    lines.extend(
        [
            "",
            "## 6. Top Confusion Pairs",
            "",
            "| True Sign | Predicted Sign | Count |",
            "| :--- | :--- | :---: |",
        ]
    )
    if pack_report["top_confusion_pairs"]:
        for pair in pack_report["top_confusion_pairs"][:15]:
            lines.append(
                f"| `{pair['true_sign']}` | `{pair['predicted_sign']}` | {pair['count']} |"
            )
    else:
        lines.append("| *(none)* | *(none)* | 0 |")

    lines.append("")
    return "\n".join(lines)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _default_datasets_root(repo_root: Path) -> Path:
    candidate = repo_root / "datasets"
    if candidate.is_dir():
        return candidate
    parent_candidate = repo_root.parent.parent / "datasets"
    if parent_candidate.is_dir():
        return parent_candidate
    return candidate


def main(argv: list[str] | None = None) -> int:
    repo_root = _default_repo_root()
    datasets_root = _default_datasets_root(repo_root)

    parser = argparse.ArgumentParser(
        description="Run ONNX VRM Sign Recognizer QC on a language pack and optional X-17 ablation."
    )
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=repo_root / "packs" / "asl-starter",
        help="Target language pack directory containing manifest.json and clips/.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=datasets_root / "models" / "sign_recognizer_vrm.onnx",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=datasets_root / "models" / "sign_recognizer_labels.json",
    )
    parser.add_argument(
        "--x17-baseline-rev",
        default="961d21a",
        help="Git revision before X-17 thumb fix for quantitative ablation (empty string to skip).",
    )
    parser.add_argument(
        "--x17-after-rev",
        default="6b30e84",
        help="Pinned git revision right after X-17 thumb fix (default: 6b30e84; empty string uses working tree).",
    )
    parser.add_argument(
        "--required-tag",
        default=None,
        help="Optional manifest tag filter (e.g. 'asl-citizen' for strict cross-dataset eval).",
    )
    parser.add_argument(
        "--evaluation-scope",
        choices=("in_distribution_qc", "cross_dataset"),
        default="in_distribution_qc",
        help="Label report as in-distribution pack QC or cross-dataset generalization (X-25).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=repo_root / "evals" / "pack_recognition_report.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=repo_root / "evals" / "pack_recognition_report.json",
    )
    args = parser.parse_args(argv)

    recognizer = OnnxSignRecognizer(args.model_path, args.labels_path)
    pack_report = evaluate_pack(args.pack_dir, recognizer, required_tag=args.required_tag)

    x17_ablation: dict[str, Any] | None = None
    if args.x17_baseline_rev and args.evaluation_scope != "cross_dataset":
        try:
            rel_pack_dir = args.pack_dir.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_pack_dir = ""
        if rel_pack_dir:
            x17_ablation = run_x17_thumb_ablation(
                repo_root=repo_root,
                pack_rel_dir=rel_pack_dir,
                baseline_rev=args.x17_baseline_rev,
                after_rev=args.x17_after_rev or None,
                recognizer=recognizer,
            )

    full_json = {
        "evaluation_scope": args.evaluation_scope,
        "pack_report": pack_report,
        "x17_ablation": x17_ablation,
        "recognizer_metrics": recognizer.metadata.get("metrics"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(full_json, indent=2) + "\n", encoding="utf-8")

    md = render_pack_report_markdown(
        pack_report,
        x17_ablation=x17_ablation,
        recognizer_meta=recognizer.metadata,
        evaluation_scope=args.evaluation_scope,
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    ov = pack_report["overall"]
    print(
        f"[evaluate_pack] {pack_report['pack_id']}: Top-1={ov['top1_acc'] * 100:.2f}%, "
        f"Top-5={ov['top5_acc'] * 100:.2f}%, MeanConf={ov['mean_target_conf']:.4f} "
        f"({ov['count']} in-vocab clips)"
    )
    if x17_ablation:
        d = x17_ablation["delta"]
        print(
            f"[evaluate_pack] X-17 Ablation ({x17_ablation['paired_clips']} clips): "
            f"Top-1 {d['top1_pp']:+.2f} pp, Top-5 {d['top5_pp']:+.2f} pp, "
            f"MeanConf {d['mean_target_conf']:+.4f}"
        )
    print(f"[evaluate_pack] Wrote {args.output_md} and {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
