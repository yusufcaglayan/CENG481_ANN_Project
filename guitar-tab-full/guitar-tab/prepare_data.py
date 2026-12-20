"""Step 0: download GuitarSet and turn every recording into training arrays.

For every recording we save one .npz file with
  cqt    (T, 192)  float16   the input "image"
  tab    (T, 6)    int8      class per string per frame (0 = silent, k = fret k-1)
  onset  (T, 6)    uint8     1 where a note starts on that string
  player int                 0..5, used for the leave-one-player-out split
  aug    int                 0 = original audio, 1.. = augmented copy (training only)

Usage (Colab / Kaggle):
  python prepare_data.py --download --root data/GuitarSet --out data/features --augment 1
"""
import argparse
import glob
import os
import urllib.request
import zipfile

import numpy as np

from gtab.common import (FPS, N_FRETS, OPEN_MIDI, SR, compute_cqt)

ZENODO = "https://zenodo.org/records/3371780/files/{}?download=1"
FILES = ["annotation.zip", "audio_mono-mic.zip"]


def download(root):
    os.makedirs(root, exist_ok=True)
    for f in FILES:
        zpath = os.path.join(root, f)
        sub = os.path.join(root, f.replace(".zip", ""))
        if os.path.isdir(sub) and os.listdir(sub):
            continue
        if not os.path.exists(zpath):
            print("downloading", f, "...")
            urllib.request.urlretrieve(ZENODO.format(f), zpath)
        os.makedirs(sub, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(sub)


def find(root, sub, pattern):
    hits = glob.glob(os.path.join(root, sub, "**", pattern), recursive=True)
    return hits[0] if hits else None


def read_jams_notes(jams_path):
    """Returns list of (start_sec, end_sec, string, fret) from a GuitarSet .jams file."""
    import jams
    jam = jams.load(jams_path, validate=False)
    notes = []
    anns = jam.search(namespace="note_midi")
    for i, ann in enumerate(anns):
        src = ann.annotation_metadata.data_source
        string = int(src) if str(src).isdigit() else i   # data_source "0".."5"
        for obs in ann.data:
            midi = int(round(obs.value))
            fret = midi - OPEN_MIDI[string]
            if 0 <= fret < N_FRETS:
                notes.append((obs.time, obs.time + obs.duration, string, fret))
    return notes


def notes_to_labels(notes, n_frames):
    tab = np.zeros((n_frames, 6), np.int8)
    onset = np.zeros((n_frames, 6), np.uint8)
    for start, end, s, fret in notes:
        a = int(round(start * FPS))
        b = max(a + 1, int(round(end * FPS)))
        if a >= n_frames:
            continue
        tab[a:b, s] = fret + 1
        onset[a, s] = 1
    return tab, onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/GuitarSet")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--augment", type=int, default=0, help="augmented copies per file")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import librosa
    from gtab.augment import random_chain

    if args.download:
        download(args.root)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    jams_files = sorted(glob.glob(os.path.join(args.root, "annotation", "**", "*.jams"),
                              recursive=True))
    print(len(jams_files), "annotation files")
    for jp in jams_files:
        base = os.path.basename(jp)[:-5]                  # e.g. 00_BN1-129-Eb_comp
        wav = find(args.root, "audio_mono-mic", base + "_mic.wav")
        if wav is None:
            print("no audio for", base)
            continue
        player = int(base.split("_")[0])
        y, _ = librosa.load(wav, sr=SR, mono=True)
        notes = read_jams_notes(jp)
        for k in range(args.augment + 1):
            out = os.path.join(args.out, f"{base}_aug{k}.npz")
            if os.path.exists(out):
                continue
            yk = y if k == 0 else random_chain(y, SR, rng)
            cqt = compute_cqt(yk)
            tab, onset = notes_to_labels(notes, len(cqt))
            np.savez_compressed(out, cqt=cqt.astype(np.float16), tab=tab, onset=onset,
                                player=player, aug=k)
        print("done", base, f"({len(notes)} notes)")


if __name__ == "__main__":
    main()
