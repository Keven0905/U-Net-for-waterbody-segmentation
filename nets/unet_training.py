import math
from functools import partial

import torch
from torch.nn import functional as F


def align(inputs, target):
    if inputs.shape[-2:] != target.shape[1:3]:
        return F.interpolate(inputs, size=target.shape[1:3], mode="bilinear", align_corners=True)
    return inputs


def CE_Loss(inputs, target, cls_weights=None, num_classes=2):
    ce = F.cross_entropy(align(inputs, target), target, weight=cls_weights,
                         ignore_index=num_classes, reduction="sum")
    valid = target != num_classes
    denominator = valid.sum() if cls_weights is None else cls_weights[target[valid]].sum()
    return ce / denominator.clamp_min(1e-7)


def Focal_Loss(inputs, target, cls_weights=None, num_classes=2, alpha=.5, gamma=2):
    ce = F.cross_entropy(align(inputs, target), target, ignore_index=num_classes, reduction="none")
    loss = (1 - torch.exp(-ce)).pow(gamma) * ce
    if cls_weights is not None:
        loss = loss * cls_weights[target.clamp_max(num_classes - 1)]
    if alpha is not None:
        loss = loss * alpha
    return loss.sum() / (target != num_classes).sum().clamp_min(1)


def Dice_loss(inputs, target, beta=1, smooth=1e-5):
    classes = inputs.size(1)
    probs = align(inputs, target).softmax(1).movedim(1, -1)
    if target.ndim == 3:
        target = F.one_hot(target, classes + 1)
    truth = target[..., :classes].to(probs.dtype)
    probs = probs * truth.sum(-1, keepdim=True)
    dims = (0, 1, 2)
    overlap = (probs * truth).sum(dims)
    total = probs.sum(dims) + beta ** 2 * truth.sum(dims)
    return 1 - (((1 + beta ** 2) * overlap + smooth) / (total + smooth)).mean()


def segmentation_loss(logits, mask, classification="focal", lambda_cls=1., beta=1.):
    classify = {"focal": Focal_Loss, "ce": CE_Loss}[classification]
    loss = lambda_cls * classify(logits, mask)
    if beta:
        loss = loss + beta * Dice_loss(logits, mask)
    return loss


def weights_init(net, init_type='normal', init_gain=0.02):
    """Parameter initialization strategies
    Supports: Normal, Xavier, Kaiming, Orthogonal initialization
    """

    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and 'Conv' in classname:
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f'Unsupported initialization: {init_type}')
        elif 'BatchNorm2d' in classname:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)

    print(f'Initializing network with {init_type} initialization')
    net.apply(init_func)


def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters,
                     warmup_iters_ratio=0.05, warmup_lr_ratio=0.1,
                     no_aug_iter_ratio=0.05, step_num=10):
    """Learning rate scheduling strategies
    Returns:
        Function that computes lr based on iteration count
    """

    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters,
                          warmup_lr_start, no_aug_iter, iters):
        """YOLOX-style warmup + cosine annealing scheduler
        1. Quadratic warmup phase
        2. Cosine annealing
        3. Final constant phase
        """
        if iters <= warmup_total_iters:
            lr = (lr - warmup_lr_start) * (iters / warmup_total_iters) ** 2 + warmup_lr_start
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr
        else:
            ratio = (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter)
            lr = min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * ratio))
        return lr

    def step_lr(lr, decay_rate, step_size, iters):
        """Stepwise learning rate decay"""
        n = iters // step_size
        return lr * (decay_rate ** n)

    # Scheduler configuration
    if lr_decay_type == "cos":
        warmup_total_iters = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        return partial(yolox_warm_cos_lr, lr, min_lr, total_iters,
                       warmup_total_iters, warmup_lr_start, no_aug_iter)

    # Step decay configuration
    decay_rate = (min_lr / lr) ** (1 / (step_num - 1))
    step_size = total_iters / step_num
    return partial(step_lr, lr, decay_rate, step_size)


def set_optimizer_lr(optimizer, lr_scheduler_func, epoch):
    """Updates optimizer's learning rate using scheduling function"""
    lr = lr_scheduler_func(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
