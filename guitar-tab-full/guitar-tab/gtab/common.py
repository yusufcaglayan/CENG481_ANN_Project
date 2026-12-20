"""Shared constants and small helpers.

Label convention (same as TabCNN):
  for every string and every frame there is ONE class out of 21
  class 0      -> string is silent
  class k>=1   -> fret (k-1) is played, i.e. class 1 = open string, class 20 = fret 19
"""
import numpy as np

# ---- audio / CQT -------------------------------------------------------------
SR = 22050            # sample rate
HOP = 512             # hop length -> 22050/512 = ~43 frames per second
N_BINS = 192          # CQT bins (8 octaves)
BINS_PER_OCT = 24     # 2 bins per semitone
FMIN = 32.70          # C1 in Hz
FPS = SR / HOP        # frames per second

# ---- guitar -------------------------------------------------------------------
N_STRINGS = 6
OPEN_MIDI = [40, 45, 50, 55, 59, 64]   # standard tuning, string 0 = low E ... 5 = high E
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]
N_FRETS = 20                            # frets 0..19
N_CLASSES = N_FRETS + 1                 # + silent
MIN_MIDI = OPEN_MIDI[0]                 # 40 (E2)
MAX_MIDI = OPEN_MIDI[-1] + N_FRETS - 1  # 83
N_PITCHES = MAX_MIDI - MIN_MIDI + 1     # 44

HAND_SPAN = 4   # max allowed (highest fret - lowest fret) among fretted notes, i.e. 5 frets


def class_to_fret(c):
    """class index -> fret number, -1 for silent."""
    return np.asarray(c) - 1


def fret_to_midi(string, fret):
    return OPEN_MIDI[string] + fret


def compute_cqt(y, sr=SR):
    """Audio -> log-magnitude CQT, shape (T, N_BINS), values roughly in [0, 1]."""
    import librosa
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=FMIN,
                           n_bins=N_BINS, bins_per_octave=BINS_PER_OCT))
    C = librosa.amplitude_to_db(C, ref=np.max, top_db=80.0)  # [-80, 0] dB
    C = (C / 80.0) + 1.0                                       # -> [0, 1]
    return C.T.astype(np.float32)
