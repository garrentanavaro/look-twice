from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from looktwice.config import load_config, parse_override
from looktwice.metrics import binary_metrics, video_level
from looktwice.thresholds import apply_platt, badge, choose_thresholds, probs_to_logits
from looktwice.train import train

DEFAULT_CANDIDATES = ["resnet50:B", "xception:B", "efficientnet_b4:A"]
RECIPE_FILES = {
    "A": "configs/train/recipe_A.yaml",
    "B": "configs/train/recipe_B.yaml",
    "C": "configs/train/recipe_C.yaml",
}


def make_actor_folds(df: pd.DataFrame, n_folds: int = 6, seed: int = 105) -> list[list[str]]:
    dev = df[df.split != "test"]
    val_actors = sorted(dev[dev.split == "val"].target.astype(str).unique().tolist())
    tr_actors = sorted(dev[dev.split == "train"].target.astype(str).unique().tolist())
    all_actors = sorted(set(val_actors) | set(tr_actors))
    if n_folds < 2 or n_folds > len(all_actors):
        raise ValueError(f"n_folds ({n_folds}) must be in [2, {len(all_actors)}]")
    rng = np.random.default_rng(seed)
    if val_actors and len(tr_actors) % (n_folds - 1) == 0 and len(tr_actors) // (n_folds - 1) == len(val_actors):
        perm = [str(a) for a in rng.permutation(tr_actors)]
        k = len(val_actors)
        return [val_actors] + [sorted(perm[i:i + k]) for i in range(0, len(perm), k)]
    perm = [str(a) for a in rng.permutation(all_actors)]
    return [sorted(chunk.tolist()) for chunk in np.array_split(perm, n_folds)]


def build_fold_index(df: pd.DataFrame, val_actors: list[str]) -> pd.DataFrame:
    dev = df[df.split != "test"].copy()
    fs = set(str(a) for a in val_actors)
    t = dev.target.astype(str)
    d = dev.donor.astype(str)
    is_real = dev.label == 0
    is_val = t.isin(fs) & (is_real | d.isin(fs))
    is_train = (~t.isin(fs)) & (is_real | (~d.isin(fs)))
    out = pd.concat([dev[is_train].assign(split="train"), dev[is_val].assign(split="val")], ignore_index=True)
    return out


def aggregate_cv(out_dir: Path, results_dir: Path, candidates: list[str], n_folds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    results_dir.mkdir(parents=True, exist_ok=True)
    fold_rows, summary_rows = [], []
    for cand in candidates:
        model, recipe = cand.split(":", 1)
        oof_parts, cand_folds = [], []
        for k in range(n_folds):
            run_name = f"cv_{model}_{recipe}_f{k}"
            run_dir = out_dir / run_name
            sp = run_dir / "summary.json"
            vp = run_dir / "val_preds.csv"
            if not sp.exists() or not vp.exists():
                continue
            s = json.loads(sp.read_text())
            s["fold"] = k
            s["candidate"] = cand
            fold_rows.append(s)
            cand_folds.append(s)
            oof_parts.append(pd.read_csv(vp).assign(fold=k))
        if not oof_parts:
            continue
        oof = pd.concat(oof_parts, ignore_index=True)
        oof_path = results_dir / f"oof_{model}_{recipe}.csv"
        oof.to_csv(oof_path, index=False)
        logits = oof["logit"].to_numpy() if "logit" in oof.columns else probs_to_logits(oof.prob)
        thr = choose_thresholds(oof.label, oof.prob, target_acc=0.95, logits=logits, calibrate=True)
        p_cal = apply_platt(logits, thr["calib_a"], thr["calib_b"])
        fm = binary_metrics(oof.label, p_cal, thr["t"])
        vid = video_level(oof.assign(prob=p_cal))
        vm = binary_metrics(vid.label, vid.prob, thr["t"])
        b = badge(p_cal, thr["lo"], thr["hi"])
        conf = b != "uncertain"
        cf_df = pd.DataFrame(cand_folds)
        summary_rows.append({
            "candidate": cand, "model": model, "recipe": recipe, "folds_done": len(cand_folds),
            "fold_val_auc_mean": float(cf_df["val_auc"].mean()),
            "fold_val_auc_sd": float(cf_df["val_auc"].std(ddof=1)) if len(cf_df) > 1 else 0.0,
            "fold_val_f1_mean": float(cf_df["val_f1"].mean()),
            "fold_val_f1_sd": float(cf_df["val_f1"].std(ddof=1)) if len(cf_df) > 1 else 0.0,
            "fold_video_auc_mean": float(cf_df["val_video_auc"].mean()),
            "fold_video_auc_sd": float(cf_df["val_video_auc"].std(ddof=1)) if len(cf_df) > 1 else 0.0,
            "oof_n": int(len(oof)), "oof_frame_auc": fm["auc"], "oof_frame_f1": fm["f1"],
            "oof_video_auc": vm["auc"], "oof_video_f1": vm["f1"],
            "calib_a": thr["calib_a"], "calib_b": thr["calib_b"],
            "t": thr["t"], "lo": thr["lo"], "hi": thr["hi"],
            "oof_uncertain_frac": float((~conf).mean()),
            "oof_manipulated_frac": float((b == "manipulated").mean()),
            "oof_confident_acc": thr["confident_acc"], "reached": thr["reached"],
        })
    folds_df = pd.DataFrame(fold_rows)
    sum_df = pd.DataFrame(summary_rows)
    if len(folds_df):
        folds_df.to_csv(results_dir / "cv_folds.csv", index=False)
    if len(sum_df):
        sum_df = sum_df.sort_values(["fold_val_auc_mean", "oof_video_auc"], ascending=False)
        sum_df.to_csv(results_dir / "cv_summary.csv", index=False)
    return folds_df, sum_df


def main(argv=None):
    p = argparse.ArgumentParser(prog="looktwice.cv")
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/cv"))
    p.add_argument("--results", type=Path, default=Path("results/cv"))
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--seed", type=int, default=105)
    p.add_argument("--candidate", action="append", default=[])
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--collect", action="store_true")
    args = p.parse_args(argv)

    candidates = args.candidate or list(DEFAULT_CANDIDATES)
    global_ov = dict(map(parse_override, args.set))
    df = pd.read_csv(args.index, dtype={"target": str, "donor": str})
    folds = make_actor_folds(df, args.folds, args.seed)
    folds_dir = args.out / "_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    (folds_dir / "folds.json").write_text(json.dumps({"seed": args.seed, "folds": folds}, indent=2))

    fold_csvs = []
    for k, actors in enumerate(folds):
        fcsv = folds_dir / f"fold_{k}.csv"
        fdf = build_fold_index(df, actors)
        fdf.to_csv(fcsv, index=False)
        fold_csvs.append(fcsv)

    jobs = []
    for cand in candidates:
        model, recipe = cand.split(":", 1)
        for k in range(len(folds)):
            name = f"cv_{model}_{recipe}_f{k}"
            if args.only and not any(o in name for o in args.only):
                continue
            jobs.append((name, model, recipe, k, fold_csvs[k]))

    if not args.collect:
        for i, (name, model, recipe, k, fcsv) in enumerate(jobs, 1):
            done = (args.out / name / "summary.json").exists()
            status = "skip (done)" if done and not args.rerun else "run"
            print(f"[{i}/{len(jobs)}] {name}: {status} val_actors={folds[k]}")
            if args.dry_run or (done and not args.rerun):
                continue
            files = ["configs/train/base.yaml", RECIPE_FILES[recipe]]
            ov = {**global_ov, "model.name": model, "run_name": name, "out_dir": str(args.out),
                  "data.index": str(fcsv), "data.root": str(args.index.parent)}
            try:
                train(load_config(files, ov))
            except Exception:
                traceback.print_exc()

    if not args.dry_run:
        _, summary = aggregate_cv(args.out, args.results, candidates, len(folds))
        if len(summary):
            print(summary[["candidate", "folds_done", "fold_val_auc_mean", "fold_val_auc_sd",
                           "oof_frame_auc", "oof_video_auc", "lo", "hi", "oof_uncertain_frac",
                           "oof_confident_acc", "reached"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
