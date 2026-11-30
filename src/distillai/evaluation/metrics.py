import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return round(hits / len(relevant), 4)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return round(hits / k, 4)


def f1_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    prec = precision_at_k(retrieved, relevant, k)
    rec = recall_at_k(retrieved, relevant, k)
    if prec + rec <= 0.0:
        return 0.0
    return round(2.0 * prec * rec / (prec + rec), 4)


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if any(doc_id in relevant for doc_id in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return round(1.0 / idx, 4)
    return 0.0


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(
        (2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(retrieved: list[str], relevance_grades: dict[str, int], k: int) -> float:
    if k <= 0 or not relevance_grades:
        return 0.0
    actual_rels = [relevance_grades.get(doc_id, 0) for doc_id in retrieved[:k]]
    ideal_rels = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0
    return round(dcg_at_k(actual_rels, k) / idcg, 4)


def roc_auc(y_true: list[bool], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores, strict=True) if y]
    neg = [s for y, s in zip(y_true, scores, strict=True) if not y]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def binary_classification_metrics(
    y_true: list[bool],
    y_pred: list[bool],
    scores: list[float] | None = None,
) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred, strict=True):
        if yp and yt:
            tp += 1
        elif yp and not yt:
            fp += 1
        elif not yp and not yt:
            tn += 1
        else:
            fn += 1

    total = max(1, tp + fp + tn + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    accuracy = (tp + tn) / total
    fpr = fp / max(1, fp + tn)

    out: dict[str, float] = {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fpr": round(fpr, 4),
    }
    if scores is not None and len(scores) == len(y_true):
        out["roc_auc"] = roc_auc(y_true, scores)
        pos_s = [s for y, s in zip(y_true, scores, strict=True) if y]
        neg_s = [s for y, s in zip(y_true, scores, strict=True) if not y]
        pos_mean = sum(pos_s) / max(1, len(pos_s))
        neg_mean = sum(neg_s) / max(1, len(neg_s))
        out["signal_mean"] = round(pos_mean, 2)
        out["noise_mean"] = round(neg_mean, 2)
        out["score_margin"] = round(pos_mean - neg_mean, 2)
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    weight = idx - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 3)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
