"""Evaluate trained models on their held-out player, with both decoders.

  python evaluate.py runs/crnn            # one configuration, all folds found inside
  python evaluate.py runs/*               # every configuration -> results table

For every fold:
  1. tune lambda of the Viterbi decoder on the VALIDATION recordings (never on test!)
  2. on the TEST player compute metrics for argmax decoding and Viterbi decoding
Results are averaged over folds and written to results.md / results.json.
"""
import glob
import json
import os
import sys

import numpy as np

from gtab.data import load
from gtab.decode import argmax_decode, viterbi_decode
from gtab.infer import load_model, predict
from gtab.metrics import average, frame_metrics, note_metrics, playability
from gtab.notes import tab_to_notes

LAMBDAS = [0.0, 0.1, 0.3, 1.0, 3.0]
COLS = ["pitch_f", "tab_p", "tab_r", "tab_f", "tdr", "note_f", "span_ok", "move_per_sec"]


def run_files(model, files, decoders, device):
    out = {k: [] for k in decoders}
    for path in files:
        cqt, ref, ref_on = load(path)
        logp, onp = predict(model, cqt, device)
        ref_notes = tab_to_notes(ref, ref_on, min_frames=1)
        for k, dec in decoders.items():
            pred = dec(logp)
            m = frame_metrics(pred, ref)
            m.update(note_metrics(tab_to_notes(pred, onp), ref_notes))
            m.update(playability(pred))
            out[k].append(m)
    return {k: average(v) for k, v in out.items()}


def eval_fold(fold_dir, device):
    model, cfg = load_model(os.path.join(fold_dir, "model.pt"), device)
    info = json.load(open(os.path.join(fold_dir, "train_log.json")))
    val_res = run_files(model, info["val_files"],
                        {lam: (lambda lp, l=lam: viterbi_decode(lp, l)) for lam in LAMBDAS}, device)
    best_lam = max(LAMBDAS, key=lambda l: val_res[l]["tab_f"])
    test = run_files(model, info["test_files"],
                     {"argmax": argmax_decode,
                      "viterbi": lambda lp: viterbi_decode(lp, best_lam)}, device)
    # playability of the human-written GuitarSet tabs, as reference
    test["human"] = average([playability(load(p)[1]) for p in info["test_files"]])
    test["lambda"] = best_lam
    json.dump(test, open(os.path.join(fold_dir, "test_results.json"), "w"), indent=1)
    return test


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dirs = sys.argv[1:] or sorted(glob.glob("runs/*"))
    table, everything = [], {}
    human = []
    for rd in run_dirs:
        folds = sorted(glob.glob(os.path.join(rd, "fold*", "model.pt")))
        if not folds:
            continue
        res = [eval_fold(os.path.dirname(f), device) for f in folds]
        name = os.path.basename(rd.rstrip("/"))
        for dec in ["argmax", "viterbi"]:
            avg = average([r[dec] for r in res])
            table.append((f"{name} + {dec}", len(res), avg))
            everything[f"{name}+{dec}"] = avg
        human += [r["human"] for r in res]
        print(name, "lambdas chosen:", [r["lambda"] for r in res])

    lines = ["| model + decoder | folds | " + " | ".join(COLS) + " |",
             "|---|---|" + "---|" * len(COLS)]
    for name, n, avg in table:
        lines.append(f"| {name} | {n} | " + " | ".join(f"{avg[c]:.3f}" for c in COLS) + " |")
    if human:
        h = average(human)
        lines.append(f"| human GuitarSet tabs | | " + " | ".join(
            f"{h[c]:.3f}" if c in h else "" for c in COLS) + " |")
    md = "\n".join(lines)
    print(md)
    open("results.md", "w").write(md + "\n")
    json.dump(everything, open("results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
