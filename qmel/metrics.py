"""Security-oriented metrics for binary IDS evaluation (positive class = attack = +1)."""
import numpy as onp
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, average_precision_score


def ids_metrics(y_true, scores, threshold: float = 0.0) -> dict:
    y_pred = onp.where(scores >= threshold, 1, -1)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1, 1]).ravel()
    return {
        "acc": (tp + tn) / len(y_true),
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "recall_DR": tp / max(tp + fn, 1),        # detection rate: attacks caught
        "FPR": fp / max(fp + tn, 1),              # false alarms on benign traffic (SOC cost!)
        "FNR": fn / max(fn + tp, 1),              # missed attacks (security cost!)
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }
