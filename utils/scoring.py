import torch


def confusion(prediction, mask):
    valid = mask != 2
    index = (mask * 2 + prediction)[valid]
    return torch.bincount(index, minlength=4).reshape(2, 2)


def metrics(matrix):
    matrix = matrix.double()
    tp = matrix.diag()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    union = actual + predicted - tp
    return {
        "F1": (2 * tp[1] / (actual[1] + predicted[1]).clamp_min(1)).item(),
        "PA": (tp.sum() / matrix.sum().clamp_min(1)).item(),
        "mIoU": (tp / union.clamp_min(1)).mean().item(),
        "mPA": (tp / actual.clamp_min(1)).mean().item(),
        "mPrecision": (tp / predicted.clamp_min(1)).mean().item(),
    }
