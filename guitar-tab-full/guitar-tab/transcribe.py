"""Audio file -> tab.   python transcribe.py song.wav --model runs/crnn/fold0/model.pt

Writes  song.tab.txt   (ASCII tab)
        song.musicxml  (open in MuseScore -> tab staff, playable)
        song.synth.wav (the tab played back by a simple synthesizer)
"""
import argparse
import os

import numpy as np


def transcribe(audio_path, model_path, lam=1.0, decoder="viterbi", bpm=None, device="cpu"):
    import librosa
    from gtab.common import SR, compute_cqt
    from gtab.decode import argmax_decode, viterbi_decode
    from gtab.infer import load_model, predict
    from gtab.notes import tab_to_notes

    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    model, _ = load_model(model_path, device)
    logp, onp = predict(model, compute_cqt(y), device)
    tab = viterbi_decode(logp, lam) if decoder == "viterbi" else argmax_decode(logp)
    notes = tab_to_notes(tab, onp)
    if bpm is None:
        t, _ = librosa.beat.beat_track(y=y, sr=SR)
        bpm = float(np.atleast_1d(t)[0]) or 120.0
        if not 50 <= bpm <= 220:
            bpm = 120.0
    return notes, bpm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--decoder", default="viterbi", choices=["viterbi", "argmax"])
    ap.add_argument("--bpm", type=float, default=None)
    args = ap.parse_args()

    import soundfile as sf
    from gtab.common import SR
    from gtab.export import ascii_tab, musicxml
    from gtab.synth import render

    notes, bpm = transcribe(args.audio, args.model, args.lam, args.decoder, args.bpm)
    base = os.path.splitext(args.audio)[0]
    txt = ascii_tab(notes, bpm)
    open(base + ".tab.txt", "w").write(txt)
    open(base + ".musicxml", "w").write(musicxml(notes, bpm, os.path.basename(base)))
    sf.write(base + ".synth.wav", render(notes), SR)
    print(txt)
    print(f"{len(notes)} notes -> {base}.tab.txt / .musicxml / .synth.wav")


if __name__ == "__main__":
    main()
