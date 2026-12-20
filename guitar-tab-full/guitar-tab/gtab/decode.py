"""Turning network probabilities into a tab.

argmax_decode  : baseline - every string, every frame, take the most likely class.
viterbi_decode : OUR CONTRIBUTION - hand-movement-aware decoding.

Idea of viterbi_decode
----------------------
The hidden state is the HAND POSITION h = the lowest fret the index finger covers.
At position h the hand can reach frets h .. h+HAND_SPAN (5 frets), plus open strings,
plus leaving a string silent.

score(path) = sum_t  emission(t, h_t)  -  lam * sum_t |h_t - h_{t-1}|
   emission(t, h) = how much the network likes the best tab that is reachable from h
                  = sum over strings of  max_{reachable class c} log p(string, c)
   lam            = how much we punish moving the hand (tuned on validation data)

Dynamic programming (Viterbi) finds the best path over the WHOLE recording in
O(T * H^2) time instead of trying all H^T paths.  With lam = 0 it only enforces
"every chord fits in one hand"; with large lam the hand barely moves.
"""
import numpy as np

from .common import HAND_SPAN, N_CLASSES, N_FRETS

POSITIONS = np.arange(1, N_FRETS - HAND_SPAN)       # h = 1 .. 15


def reachable_mask():
    """(H, 21) True where class c is playable when the hand is at position h."""
    m = np.zeros((len(POSITIONS), N_CLASSES), bool)
    m[:, 0] = True          # silent
    m[:, 1] = True          # open string
    for i, h in enumerate(POSITIONS):
        m[i, h + 1: h + HAND_SPAN + 2] = True       # frets h .. h+HAND_SPAN  (class = fret+1)
    return m


def argmax_decode(logp):
    """logp: (T, 6, 21) log-probabilities -> tab (T, 6) of classes."""
    return logp.argmax(-1)


def viterbi_decode(logp, lam=1.0, return_positions=False):
    T = logp.shape[0]
    mask = reachable_mask()                                       # (H, 21)
    H = mask.shape[0]
    masked = np.where(mask[None, None], logp[:, :, None, :], -np.inf)   # (T, 6, H, 21)
    best_cls = masked.argmax(-1)                                   # (T, 6, H)
    emis = masked.max(-1).sum(1)                                   # (T, H)

    move = lam * np.abs(POSITIONS[:, None] - POSITIONS[None, :])   # (H_prev, H)
    D = emis[0].copy()
    back = np.zeros((T, H), np.int64)
    for t in range(1, T):
        cand = D[:, None] - move                                   # (H_prev, H)
        back[t] = cand.argmax(0)
        D = emis[t] + cand.max(0)

    path = np.zeros(T, np.int64)
    path[-1] = D.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    tab = best_cls[np.arange(T), :, path]                          # (T, 6)
    if return_positions:
        return tab, POSITIONS[path]
    return tab
