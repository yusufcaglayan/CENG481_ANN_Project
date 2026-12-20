# Polyphonic Guitar Transcription to Tablature (CENG 481)

Audio → CQT → CRNN (CNN + BiGRU, tablature head + onset head) → playability-aware decoding → tab (ASCII / MusicXML).

## Pipeline
| Step | File |
|---|---|
| Download GuitarSet, CQT + frame labels, augmentation | `prepare_data.py`, `gtab/augment.py` |
| Model: CRNN and TabCNN baseline | `gtab/model.py` |
| Losses: cross-entropy + onset BCE + **playability loss** | `gtab/losses.py` |
| Training, leave-one-player-out, early stopping | `train.py`, `gtab/data.py` |
| **Hand-movement-aware Viterbi decoding** | `gtab/decode.py` |
| Metrics (pitch/tab P-R-F, TDR, note F1, playability) | `gtab/metrics.py`, `evaluate.py` |
| Frames → notes → ASCII tab / MusicXML / synth audio | `gtab/notes.py`, `gtab/export.py`, `gtab/synth.py` |
| CLI and web demo | `transcribe.py`, `app.py` |

## Quick start (Colab, T4 GPU)
```bash
pip install -r requirements.txt
python prepare_data.py --download --root data/GuitarSet --out data/features --augment 1
python train.py --test-player 0          # one fold, full model
python evaluate.py runs/crnn             # argmax vs Viterbi, writes results.md
FOLDS="0 1 2 3 4 5" bash run_all.sh      # all ablations + TabCNN baseline
python transcribe.py my_recording.wav --model runs/crnn/fold0/model.pt
python app.py --model runs/crnn/fold0/model.pt --share
```
Or open `colab_notebook.ipynb`.

Smoke test without the real data: `python make_synthetic.py data/Synthetic 3` then
`python prepare_data.py --root data/Synthetic --out data/feat_syn`.

## Ablations
| Run | Flag |
|---|---|
| full model | – |
| CNN only (no recurrent layer) | `--no-rnn` |
| no onset head | `--no-onset` |
| no playability loss | `--play-weight 0` |
| no hand-movement decoding | `argmax` rows in `evaluate.py` |
| TabCNN baseline | `--arch tabcnn --no-onset --play-weight 0` |
