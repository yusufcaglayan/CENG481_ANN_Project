"""Train one model on one cross-validation fold.

Examples
  python train.py --test-player 0                       # full model
  python train.py --test-player 0 --no-rnn              # ablation: CNN only
  python train.py --test-player 0 --no-onset            # ablation: no onset head
  python train.py --test-player 0 --play-weight 0       # ablation: no playability loss
  python train.py --test-player 0 --arch tabcnn --play-weight 0 --no-onset   # baseline
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from gtab.data import ChunkDataset, load, split
from gtab.decode import argmax_decode
from gtab.infer import predict
from gtab.losses import total_loss
from gtab.metrics import average, frame_metrics
from gtab.model import build_model


def evaluate_files(model, files, device):
    res = []
    for d in files:
        cqt, tab, _ = load(d["path"])
        logp, _ = predict(model, cqt, device)
        m = frame_metrics(argmax_decode(logp), tab)
        m["ce"] = float(-np.take_along_axis(logp, tab[..., None], -1).mean())
        res.append(m)
    return average(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/features")
    ap.add_argument("--test-player", type=int, default=0)
    ap.add_argument("--arch", default="crnn", choices=["crnn", "tabcnn"])
    ap.add_argument("--no-rnn", action="store_true")
    ap.add_argument("--no-onset", action="store_true")
    ap.add_argument("--play-weight", type=float, default=0.1)
    ap.add_argument("--play-warmup", type=int, default=5,
                    help="epochs over which the playability weight ramps up from 0")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {"arch": args.arch, "rnn": not args.no_rnn, "onset": not args.no_onset,
           "play_weight": args.play_weight, "aug": not args.no_aug,
           "test_player": args.test_player}
    name = (f"{args.arch}" + ("_nornn" if args.no_rnn else "") + ("_noonset" if args.no_onset else "")
            + ("_noplay" if args.play_weight == 0 else "") + ("_noaug" if args.no_aug else ""))
    out = args.out or os.path.join("runs", name, f"fold{args.test_player}")
    os.makedirs(out, exist_ok=True)

    train_f, val_f, test_f = split(args.data, args.test_player, use_aug=not args.no_aug)
    print(f"{name} fold {args.test_player}: train {len(train_f)} val {len(val_f)} test {len(test_f)} files")
    dl = DataLoader(ChunkDataset(train_f, args.chunk), batch_size=args.batch, shuffle=True,
                    drop_last=True, num_workers=2)

    model = build_model(cfg).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # halve the learning rate when the validation loss stops improving
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    best, bad, log = -1, 0, []
    for ep in range(args.epochs):
        model.train()
        t0, parts_sum, n = time.time(), {}, 0
        for x, y, o in dl:
            x, y, o = x.to(device), y.to(device), o.to(device)
            tab_logits, onset_logits = model(x)
            # learn the notes first, then gradually add the playability penalty
            w_play = args.play_weight * min(1.0, ep / max(args.play_warmup, 1))
            loss, parts = total_loss(tab_logits, onset_logits, y, o, w_play=w_play)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0) + v
            n += 1
        model.eval()
        val = evaluate_files(model, val_f, device)
        sched.step(val["ce"])
        row = {"epoch": ep, **{k: v / max(n, 1) for k, v in parts_sum.items()},
               "val_ce": val["ce"], "val_tab_f": val["tab_f"], "val_pitch_f": val["pitch_f"], "sec": time.time() - t0}
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
        score = val["tab_f"] - 1e-3 * val["ce"]   # tab F1; val loss breaks ties early on
        if score > best:                  # early stopping on validation tab F1
            best, bad = score, 0
            torch.save({"cfg": cfg, "state": model.state_dict()}, os.path.join(out, "model.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop")
                break
    json.dump({"cfg": cfg, "log": log, "best_val_tab_f": best,
               "val_files": [d["path"] for d in val_f], "test_files": [d["path"] for d in test_f]},
              open(os.path.join(out, "train_log.json"), "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
