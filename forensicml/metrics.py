"""Edit alignment, error rates and a validation-only confidence mapping."""

import math

import numpy as np


def align(reference, prediction):
    length, width = len(reference), len(prediction)
    table = np.zeros((length + 1, width + 1), dtype=int)
    table[:, 0] = np.arange(length + 1)
    table[0, :] = np.arange(width + 1)
    for i, expected in enumerate(reference, 1):
        for j, actual in enumerate(prediction, 1):
            table[i, j] = min(table[i - 1, j] + 1, table[i, j - 1] + 1,
                              table[i - 1, j - 1] + (expected != actual))
    pairs = []
    i, j = length, width
    while i or j:
        if i and j and table[i, j] == table[i - 1, j - 1] + (reference[i - 1] != prediction[j - 1]):
            pairs.append((reference[i - 1], prediction[j - 1]))
            i, j = i - 1, j - 1
        elif i and table[i, j] == table[i - 1, j] + 1:
            pairs.append((reference[i - 1], None))
            i -= 1
        else:
            pairs.append((None, prediction[j - 1]))
            j -= 1
    return int(table[-1, -1]), list(reversed(pairs))


def aggregate(rows):
    if not rows:
        raise ValueError("No rows to evaluate")
    word_errors = char_errors = words = chars = 0
    for row in rows:
        reference, prediction = row["text"], row["prediction"]
        word_errors += align(reference.split(), prediction.split())[0]
        char_errors += align(reference, prediction)[0]
        words += len(reference.split())
        chars += len(reference)
    covered = [row for row in rows if not row["abstained"]]
    probabilities = np.array([row["confidence"] for row in rows])
    matches = np.array([row["text"] == row["prediction"] for row in rows])
    calibration = reliability(probabilities, matches)
    return {
        "count": len(rows), "wer": word_errors / words, "cer": char_errors / chars,
        "word_accuracy": 1 - word_errors / words, "character_accuracy": 1 - char_errors / chars,
        "exact_match": float(matches.mean()), "coverage": len(covered) / len(rows),
        "visual_failure_rate": sum(bool(row["failure"]) for row in rows) / len(rows),
        "selective_exact_match": np.mean([row["text"] == row["prediction"] for row in covered]).item() if covered else None,
        "brier": float(np.mean((probabilities - matches) ** 2)),
        "ece": sum(item["count"] / len(rows) * abs(item["accuracy"] - item["confidence"]) for item in calibration),
        "calibration_bins": calibration, "median_ms": float(np.median([row["ms"] for row in rows])),
        "p95_ms": float(np.percentile([row["ms"] for row in rows], 95)),
    }


def reliability(probabilities, matches):
    bins = np.minimum((probabilities * 10).astype(int), 9)
    return [
        dict(count=int(mask.sum()), confidence=float(probabilities[mask].mean()), accuracy=float(matches[mask].mean()))
        for index in range(10) if (mask := bins == index).any()
    ]


def fit_calibration(rows, target_precision=0.80):
    eligible = sorted((row for row in rows if row["prediction"] and not row["failure"]),
                      key=lambda row: row["score"])
    if not eligible:
        return {"edges": [], "values": [], "threshold": None, "n": 0, "target": target_precision}
    scores = np.array([row["score"] for row in eligible])
    labels = np.array([row["prediction"] == row["text"] for row in eligible])
    # Up to five quantile bins with equal-score observations kept together.
    interior = np.unique(np.quantile(scores, [0.2, 0.4, 0.6, 0.8]))
    edges = interior[(interior > scores[0]) & (interior < scores[-1])].tolist()
    index = np.searchsorted(edges, scores, side="right")
    values = [float((labels[index == k].sum() + 1) / ((index == k).sum() + 2)) for k in range(len(edges) + 1)]
    confidence = np.asarray(values)[index]
    threshold = None
    for candidate in sorted(set(values)):
        selected = labels[confidence >= candidate]
        if len(selected) < 5:
            continue
        # One-sided 95% Wilson lower bound reduces optimistic selection on small samples.
        n, p, z = len(selected), float(selected.mean()), 1.644854
        lower = (p + z*z/(2*n) - z * math.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)
        if lower >= target_precision:
            threshold = candidate
            break
    return {"edges": edges, "values": values, "threshold": threshold, "n": len(eligible), "target": target_precision}


def assess(text, score, quality, calibration):
    values = calibration["values"]
    if not text or quality < 0.8 or not values:
        return 0.0, True
    index = np.searchsorted(calibration["edges"], score, side="right")
    confidence = values[index]
    threshold = calibration["threshold"]
    return confidence, threshold is None or confidence < threshold
