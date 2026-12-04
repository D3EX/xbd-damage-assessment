"""Perte (entropie croisée lissée + terme ordinal) et conversion des sorties en probabilités."""
import torch
import torch.nn.functional as F


def damage_loss(logits, ord_logits, y, smoothing=0.1, ord_weight=0.5):
    ce = F.cross_entropy(logits.float(), y, label_smoothing=smoothing)
    tgt = torch.stack([y > 0, y > 1, y > 2], dim=1).float()      # cumulatif : « au moins minor », « au moins major », « détruit »
    return ce + ord_weight * F.binary_cross_entropy_with_logits(ord_logits.float(), tgt)


def to_probs(logits, ord_logits):
    """Moyenne de la tête classe (softmax) et de la tête ordinale (probas cumulées rendues décroissantes)."""
    p_cls = logits.float().softmax(dim=1)
    c = torch.cummin(ord_logits.float().sigmoid(), dim=1).values
    p_ord = torch.stack([1 - c[:, 0], c[:, 0] - c[:, 1], c[:, 1] - c[:, 2], c[:, 2]], dim=1).clamp_min(1e-6)
    p = 0.5 * (p_cls + p_ord)
    return p / p.sum(dim=1, keepdim=True)
