"""ML evaluation harness (§9.4).

Runs deterministic offline evaluation against dataset cards and emits JSON and
HTML reports referenced by model cards. Heavy evaluations run on demand, not
in CI.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS, canonical_from_schema
from pecha.domain.facial.measurements import distance


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-9)


def _nme(points_a: list[list[float]], points_b: list[list[float]], interocular: float) -> float | None:
    if interocular <= 0:
        return None
    if len(points_a) != len(points_b):
        return None
    total = sum(distance(a, b) for a, b in zip(points_a, points_b, strict=False))
    return total / (len(points_a) * interocular)


def evaluate_detection(
    predictions: list[tuple[tuple[float, float, float, float], float | None]],
    ground_truth: list[tuple[float, float, float, float]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Detection evaluation: AP@0.5, false positives, mean IoU."""
    matched_gt = [False] * len(ground_truth)
    true_positives = 0
    false_positives = 0
    ious: list[float] = []

    for box, _score in predictions:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(ground_truth):
            if matched_gt[idx]:
                continue
            iou = _iou(box, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_threshold and best_idx >= 0:
            matched_gt[best_idx] = True
            true_positives += 1
            ious.append(best_iou)
        else:
            false_positives += 1

    false_negatives = sum(1 for m in matched_gt if not m)
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    mean_iou = sum(ious) / max(1, len(ious))

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-9, precision + recall),
        "mean_iou": mean_iou,
        "fp_per_image": false_positives,
    }


def evaluate_landmarks(
    predictions: list[list[list[float]]],
    ground_truth: list[list[list[float]]],
    schema_id: str = "pecha.lm5",
) -> dict[str, Any]:
    """Landmark evaluation: mean NME normalised by inter-ocular distance."""
    schema = DEFAULT_LANDMARK_SCHEMAS.get(schema_id)
    if schema is None:
        raise ValueError(f"Unknown landmark schema {schema_id!r}")

    nmes: list[float] = []
    failures = 0
    for pred, gt in zip(predictions, ground_truth, strict=False):
        try:
            pred_canonical = canonical_from_schema(schema, pred)
            gt_canonical = canonical_from_schema(schema, gt)
            points_a = [list(p) for p in pred_canonical]
            points_b = [list(p) for p in gt_canonical]
            interocular = distance(points_a[0], points_a[1])
            nme = _nme(points_a, points_b, interocular)
            if nme is None:
                failures += 1
                continue
            nmes.append(nme)
            if nme > 0.10:
                failures += 1
        except Exception:
            failures += 1

    mean_nme = sum(nmes) / max(1, len(nmes))
    failure_rate = failures / max(1, len(predictions))

    return {
        "mean_nme": mean_nme,
        "failure_rate": failure_rate,
        "nme_gate_0.05": mean_nme <= 0.05,
        "failure_gate_0.03": failure_rate <= 0.03,
    }


def evaluate_segmentation(
    predictions: list[Any],
    ground_truth: list[Any],
    label_count: int,
) -> dict[str, Any]:
    """Segmentation evaluation: mean IoU over canonical labels."""
    per_label_iou: dict[int, list[float]] = {label: [] for label in range(label_count)}
    for pred, gt in zip(predictions, ground_truth, strict=False):
        pred_arr = np.asarray(pred)
        gt_arr = np.asarray(gt)
        for label in range(label_count):
            pred_mask = pred_arr == label
            gt_mask = gt_arr == label
            inter = int(np.logical_and(pred_mask, gt_mask).sum())
            union = int(np.logical_or(pred_mask, gt_mask).sum())
            iou = inter / max(1, union)
            per_label_iou[label].append(iou)

    mean_iou = sum(
        sum(v) / max(1, len(v)) for v in per_label_iou.values()
    ) / max(1, label_count)
    per_label_mean = {
        label: sum(v) / max(1, len(v)) for label, v in per_label_iou.items()
    }

    return {
        "mean_iou": mean_iou,
        "per_label_iou": {str(k): v for k, v in per_label_mean.items()},
        "skin_iou_gate_0.80": per_label_mean.get(1, 0.0) >= 0.80,
        "eyes_iou_gate_0.80": min(per_label_mean.get(2, 0.0), per_label_mean.get(3, 0.0)) >= 0.80,
        "mouth_iou_gate_0.80": min(per_label_mean.get(7, 0.0), per_label_mean.get(8, 0.0)) >= 0.80,
    }


def write_json_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_html_report(path: Path, report: dict[str, Any]) -> None:
    """Minimal HTML report referencing the JSON results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'><title>Pecha ML Evaluation Report</title>",
        "<style>body{font-family:sans-serif;max-width:900px;margin:2em;padding:1em;}"
        "table{border-collapse:collapse;width:100%;}th,td{border:1px solid #ccc;padding:0.5em;}"
        "th{background:#f4f4f4;}.pass{color:#2e7d32;}.fail{color:#c62828;}</style>",
        "</head><body>",
        f"<h1>Pecha ML Evaluation Report</h1>",
        f"<p>Generated: {report.get('generated_at', _utc_now())}</p>",
        "<h2>Results</h2>",
        "<pre>" + json.dumps(report.get("results", {}), indent=2) + "</pre>",
        "</body></html>",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_report(task: str, results: dict[str, Any], gates: dict[str, bool]) -> dict[str, Any]:
    """Assemble a full evaluation report with gate outcomes."""
    return {
        "task": task,
        "generated_at": _utc_now(),
        "results": results,
        "gates": gates,
        "all_gates_passed": bool(gates) and all(gates.values()),
    }
