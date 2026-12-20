"""Training losses.

total = CE(tablature) + w_onset * BCE(onset) + w_play * playability_penalty
"""
import torch
import torch.nn.functional as F

from .common import HAND_SPAN, N_CLASSES, N_STRINGS


def _stretch_mask(device):
    """M[c, d] = 1 if classes c and d are both FRETTED notes (fret >= 1) whose frets
    differ by more than HAND_SPAN -> nobody can hold both at the same time.
    Open strings (class 1) and silence (class 0) never cost anything."""
    c = torch.arange(N_CLASSES, device=device)
    fretted = c >= 2
    far = (c[:, None] - c[None, :]).abs() > HAND_SPAN
    return (fretted[:, None] & fretted[None, :] & far).float()


def playability_loss(tab_logits):
    """Expected number of impossible string pairs per frame.

    For two strings i, j the probability that the network plays fret c on i AND fret d on j
    is p_i(c) * p_j(d) (treating strings as independent). Summing that over all
    impossible (c, d) pairs gives a smooth, differentiable penalty.
    """
    P = tab_logits.softmax(-1)                          # (B, T, 6, 21)
    M = _stretch_mask(P.device)
    Q = torch.einsum("btic,cd->btid", P, M)             # (B, T, 6, 21)
    pair = torch.einsum("btid,btjd->btij", Q, P)        # (B, T, 6, 6) prob. of impossible pair
    iu = torch.triu_indices(N_STRINGS, N_STRINGS, offset=1, device=P.device)
    return pair[..., iu[0], iu[1]].sum(-1).mean()


def total_loss(tab_logits, onset_logits, tab, onset, w_onset=1.0, w_play=0.0):
    ce = F.cross_entropy(tab_logits.reshape(-1, N_CLASSES), tab.reshape(-1).long())
    parts = {"ce": ce.item()}
    loss = ce
    if onset_logits is not None:
        bce = F.binary_cross_entropy_with_logits(
            onset_logits, onset.float(),
            pos_weight=torch.tensor(5.0, device=onset_logits.device))  # onsets are rare
        loss = loss + w_onset * bce
        parts["onset"] = bce.item()
    if w_play > 0:
        pl = playability_loss(tab_logits)
        loss = loss + w_play * pl
        parts["play"] = pl.item()
    return loss, parts
