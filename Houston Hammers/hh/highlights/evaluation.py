"""Measure detector quality against a human-labeled validation set.

Labels JSON: {"<asset_id>": [[start, end], ...]} - intervals humans consider highlights.
Metrics: precision@k (of the top-k ranked clips, how many overlap a human highlight),
recall of human highlights found among the top-k, and mean score of matched vs unmatched.
No claim of guaranteed performance: use a held-out set of whole matches."""
from __future__ import annotations

from hh.highlights.detect import iou


def evaluate(cands_by_asset: dict[str, list[tuple[float, float, float]]], labels: dict[str, list[list[float]]],
             k: int = 5, min_iou: float = 0.3) -> dict:
    """cands_by_asset: asset -> [(start, end, score)], any order."""
    tp = ret = rel = found = 0
    matched, unmatched = [], []
    for asset, truth in labels.items():
        ranked = sorted(cands_by_asset.get(asset, []), key=lambda c: -c[2])[:k]
        rel += len(truth)
        hit_truth: set[int] = set()
        for s, e, sc in ranked:
            ret += 1
            ok = [i for i, t in enumerate(truth) if iou((s, e), (t[0], t[1])) >= min_iou]
            if ok:
                tp += 1
                hit_truth.update(ok)
                matched.append(sc)
            else:
                unmatched.append(sc)
        found += len(hit_truth)
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    return {"k": k, "precision_at_k": round(tp / ret, 3) if ret else None, "recall_of_highlights": round(found / rel, 3) if rel else None,
            "mean_score_matched": mean(matched), "mean_score_unmatched": mean(unmatched), "assets": len(labels)}
