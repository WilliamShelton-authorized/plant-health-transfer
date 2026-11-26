"""Common decoding, validation calibration and matched-category evaluation."""

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_fscore_support,
)
import numpy as np
import statistics
import torch
from plant_health.training.losses import coarse_logits, health_logit


def sample_summary(values):
    """Mean and sample standard deviation; undefined summaries remain None."""
    return (
        statistics.mean(values) if values else None,
        statistics.stdev(values) if len(values) > 1 else None,
    )


def decode(logits, taxonomy, threshold=0.5):
    q = health_logit(logits.float(), taxonomy.healthy, taxonomy.diseased).sigmoid()
    disease_ids = torch.tensor(taxonomy.diseased, device=logits.device)
    disease_choice = logits[:, taxonomy.diseased].argmax(dim=1)
    gated = torch.where(q >= threshold, disease_choice + 1, 0)
    return {
        "q": q.detach().cpu().numpy(),
        "disease_id": disease_ids[disease_choice].detach().cpu().numpy(),
        "prediction": gated.detach().cpu().numpy(),
        "flat_prediction": coarse_logits(logits, taxonomy.healthy, taxonomy.diseased)
        .argmax(1)
        .detach()
        .cpu()
        .numpy(),
    }


def choose_threshold(health, probabilities):
    """Exact validation macro-F1 sweep in probability precision, O(N log N).

    Among tied optima choose the representable threshold closest to 0.5,
    then the larger threshold. Neighbors above observed scores capture the
    open boundary of q >= tau without changing its inference semantics.
    """
    y = np.asarray(health)
    q = np.asarray(probabilities)
    if not np.issubdtype(q.dtype, np.floating):
        q = q.astype(np.float64)
    valid = np.isin(y, [0, 1])
    y, q = (y[valid], q[valid])
    candidates = np.unique(
        np.r_[
            q.dtype.type(0),
            q.dtype.type(0.5),
            q.dtype.type(1),
            q,
            np.nextafter(q, q.dtype.type(np.inf)),
        ]
    )
    order = np.argsort(q)
    sorted_q, sorted_y = (q[order], y[order].astype(np.int64))
    cumulative = np.r_[0, np.cumsum(sorted_y)]
    left = np.searchsorted(sorted_q, candidates, side="left")
    fn = cumulative[left]
    tn = left - fn
    tp = cumulative[-1] - fn
    fp = len(y) - left - tp

    def safe_divide(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator != 0,
        )

    scores = (safe_divide(2 * tp, 2 * tp + fp + fn) + safe_divide(2 * tn, 2 * tn + fp + fn)) / 2
    best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
    return float(
        max((candidates[i] for i in best), key=lambda tau: (-abs(float(tau) - 0.5), float(tau)))
    )


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def species_metrics(labels, predictions, num_classes=None, logits=None):
    labels = np.asarray(labels)
    valid = labels >= 0
    if not valid.any():
        return {"n": 0}
    supported = np.arange(num_classes) if num_classes is not None else np.unique(labels[valid])
    result = {
        "n": int(valid.sum()),
        "accuracy": float(accuracy_score(labels[valid], np.asarray(predictions)[valid])),
        "macro_f1": float(
            f1_score(
                labels[valid],
                np.asarray(predictions)[valid],
                labels=supported,
                average="macro",
                zero_division=0,
            )
        ),
    }
    if logits is not None:
        logits = np.asarray(logits)[valid]
        k = min(5, logits.shape[1])
        topk = np.argpartition(-logits, k - 1, axis=1)[:, :k]
        result["top5"] = float((topk == labels[valid, None]).any(axis=1).mean())
        precision, recall, f1, support = precision_recall_fscore_support(
            labels[valid], np.asarray(predictions)[valid], labels=supported, zero_division=0
        )
        result["per_class"] = [
            {
                "class_index": int(c),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(supported)
        ]
    return result


def disease_metrics(rows, decoded, taxonomy):
    labels = np.asarray([r["class_id"] for r in rows])
    health = np.asarray([r["health"] for r in rows])
    verified = np.asarray([r.get("label_quality", "verified") == "verified" for r in rows])
    matched = labels >= 0
    valid_h = verified & matched & np.isin(health, [0, 1])
    q, pred = (decoded["q"], decoded["prediction"])
    pred_h = pred > 0
    healthy = valid_h & (health == 0)
    positive = valid_h & (health == 1)
    result = {
        "evaluation_scope": "verified_matched_categories",
        "raw_class_count": len(taxonomy.classes),
        "healthy_class_count": len(taxonomy.healthy),
        "diseased_class_count": len(taxonomy.diseased),
        "coarse_class_count": 1 + len(taxonomy.diseased),
        "n_images": len(rows),
        "n_unmatched": int((~matched).sum()),
        "n_uncertain": int((~verified).sum()),
        "n_health": int(valid_h.sum()),
        "n_healthy": int(healthy.sum()),
        "n_diseased": int(positive.sum()),
    }
    if valid_h.any():
        result["health_confusion_labels"] = ["healthy", "diseased"]
        result["health_confusion_matrix"] = confusion_matrix(
            health[valid_h], pred_h[valid_h], labels=[0, 1]
        ).tolist()
        result["health_macro_f1"] = float(
            f1_score(
                health[valid_h], pred_h[valid_h], labels=[0, 1], average="macro", zero_division=0
            )
        )
        result["tpr"] = _ratio((pred_h & positive).sum(), positive.sum())
        result["fpr"] = _ratio((pred_h & healthy).sum(), healthy.sum())
    if len(np.unique(health[valid_h])) == 2:
        result["health_auroc"] = float(roc_auc_score(health[valid_h], q[valid_h]))
        fpr, tpr, thresholds = roc_curve(health[valid_h], q[valid_h])
        result["roc"] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": [float(t) if np.isfinite(t) else None for t in thresholds],
        }
        for target in (0.8, 0.9, 0.95):
            result[f"diagnostic_fpr_at_tpr_{target:.2f}"] = float(
                fpr[np.flatnonzero(tpr >= target)[0]]
            )
    valid_cls = valid_h
    targets = np.asarray([taxonomy.coarse(k) if k >= 0 else 0 for k in labels])
    supported = sorted(np.unique(targets[valid_cls]).tolist())
    if valid_cls.any():
        result["n_classification"] = int(valid_cls.sum())
        result["supported_coarse_labels"] = supported
        result["macro_f1"] = float(
            f1_score(
                targets[valid_cls],
                pred[valid_cls],
                labels=supported,
                average="macro",
                zero_division=0,
            )
        )
        result["flat_macro_f1"] = float(
            f1_score(
                targets[valid_cls],
                decoded["flat_prediction"][valid_cls],
                labels=supported,
                average="macro",
                zero_division=0,
            )
        )
        cm_labels = sorted(set(supported) | set(pred[valid_cls].tolist()))
        result["confusion_labels"] = cm_labels
        result["confusion_matrix"] = confusion_matrix(
            targets[valid_cls], pred[valid_cls], labels=cm_labels
        ).tolist()
        precision, recall, f1, support = precision_recall_fscore_support(
            targets[valid_cls], pred[valid_cls], labels=supported, zero_division=0
        )
        names = ["Healthy"] + [taxonomy.classes[c]["name"] for c in taxonomy.diseased]
        result["per_class"] = [
            {
                "coarse_id": int(label),
                "name": names[label],
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(supported)
        ]
    matched_positive = positive
    result["n_matched_diseased"] = int(matched_positive.sum())
    if matched_positive.any():
        result["disease_accuracy_all_positive"] = float(
            np.mean(pred[matched_positive] == targets[matched_positive])
        )
        detected = matched_positive & pred_h
        result["n_detected_matched_diseased"] = int(detected.sum())
        if detected.any():
            result["conditional_disease_macro_f1"] = float(
                f1_score(
                    targets[detected],
                    pred[detected],
                    labels=np.unique(targets[detected]),
                    average="macro",
                    zero_division=0,
                )
            )
    return result
