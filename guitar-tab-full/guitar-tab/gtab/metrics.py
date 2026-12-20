"""Evaluation metrics.

Frame-level metrics follow TabCNN (Wiggins & Kim 2019) so our numbers are comparable:
  pitch  P/R/F : is the right PITCH sounding in this frame? (position ignored)
  tab    P/R/F : is the right STRING+FRET active in this frame?
  TDR          : tablature disambiguation rate = tab true positives / pitch true positives
                 "of the pitches we got right, how often did we pick the right position?"
Note-level (mir_eval): notes with correct pitch whose onset is within 50 ms.
Playability (our new measure):
  span_ok      : share of chords (>=2 fretted notes) whose frets fit in one hand (span <= 4)
  move_per_sec : average hand movement in frets per second
"""
import numpy as np

from .common import FPS, HAND_SPAN, MIN_MIDI, N_FRETS, N_PITCHES, OPEN_MIDI


def tab_to_pitch(tab):
    """(T, 6) classes -> (T, 44) multi-hot pitches."""
    T = tab.shape[0]
    out = np.zeros((T, N_PITCHES), bool)
    for s in range(6):
        on = tab[:, s] > 0
        idx = OPEN_MIDI[s] + tab[on, s] - 1 - MIN_MIDI
        out[np.where(on)[0], idx] = True
    return out


def tab_to_onehot(tab):
    """(T, 6) classes -> (T, 6, 20) multi-hot string/fret (silence removed)."""
    T = tab.shape[0]
    out = np.zeros((T, 6, N_FRETS), bool)
    t, s = np.nonzero(tab > 0)
    out[t, s, tab[t, s] - 1] = True
    return out


def _prf(pred, ref):
    tp = np.logical_and(pred, ref).sum()
    p = tp / max(pred.sum(), 1)
    r = tp / max(ref.sum(), 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return p, r, f, tp


def frame_metrics(pred_tab, ref_tab):
    pp, pr, pf, ptp = _prf(tab_to_pitch(pred_tab), tab_to_pitch(ref_tab))
    tp_, tr, tf, ttp = _prf(tab_to_onehot(pred_tab), tab_to_onehot(ref_tab))
    return {"pitch_p": pp, "pitch_r": pr, "pitch_f": pf,
            "tab_p": tp_, "tab_r": tr, "tab_f": tf,
            "tdr": ttp / max(ptp, 1)}


def note_metrics(pred_notes, ref_notes):
    """Onset-only note F1 on pitch, via mir_eval."""
    import mir_eval
    def arr(notes):
        if not notes:
            return np.zeros((0, 2)), np.zeros(0)
        iv = np.array([[n[0], max(n[1], n[0] + 1e-3)] for n in notes])
        hz = np.array([440.0 * 2 ** ((OPEN_MIDI[n[2]] + n[3] - 69) / 12) for n in notes])
        return iv, hz
    ri, rp = arr(ref_notes)
    pi, pp = arr(pred_notes)
    if len(ri) == 0 or len(pi) == 0:
        return {"note_p": 0.0, "note_r": 0.0, "note_f": 0.0}
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, pi, pp, onset_tolerance=0.05, offset_ratio=None)
    return {"note_p": p, "note_r": r, "note_f": f}


def playability(tab):
    frets = tab.astype(int) - 1                     # -1 silent, 0 open, >=1 fretted
    chords, ok = 0, 0
    pos, moves = [], 0.0
    for t in range(len(tab)):
        f = frets[t][frets[t] >= 1]
        if len(f) >= 2:
            chords += 1
            ok += (f.max() - f.min()) <= HAND_SPAN
        if len(f):
            pos.append(f.min())
    if len(pos) > 1:
        moves = np.abs(np.diff(pos)).sum()
    return {"span_ok": ok / max(chords, 1), "move_per_sec": moves / max(len(tab) / FPS, 1e-9)}


def average(dicts):
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}
