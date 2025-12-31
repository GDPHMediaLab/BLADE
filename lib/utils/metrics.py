import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

__all__ = ["calculate_metrics"]


def calculate_metrics(output, target, threshold=None, verbose=False, simplify=True):
    """
    output: logits (N,)
    target: labels (N,)
    """

    if min(output) < 0 or max(output) > 1:
        probabilities = 1 / (1 + np.exp(-output))
    else:
        probabilities = output

    auc = roc_auc_score(target, probabilities)

    # 计算最佳阈值
    fpr, tpr, thresholds = roc_curve(target, probabilities)
    j_scores = tpr - fpr
    j_ordered = sorted(zip(j_scores, thresholds), reverse=True)
    best_threshold = j_ordered[0][1]

    # 计算预测结果
    if threshold is not None:
        best_threshold = threshold
    predictions = probabilities >= best_threshold

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(target, predictions).ravel()
    if verbose:
        print(f"Confusion matrix: tn={tn}, fp={fp}, fn={fn}, tp={tp}")

    # 计算ACC, sensitivity, specificity, PPV, NPV
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    if simplify:
        return {
            "AUC": auc,
            "ACC": accuracy,
            "SEN": sensitivity,
            "SPE": specificity,
            "PPV": ppv,
            "NPV": npv,
            "Thr": best_threshold,
        }
    
    return {
        "AUC": auc,
        "Accuracy": accuracy,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
        "Threshold": best_threshold,
    }