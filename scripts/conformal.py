import argparse

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from features import load_jsonl
from route import FROZEN, MAIN_A, MAIN_B, TIE_SEED, prepare
from train import TARGETS, feature_sets, model

ROUTERS = {"A": MAIN_A, "B": MAIN_B}
LEVELS = {
    "missed_errors": [0.05, 0.10, 0.15, 0.20],
    "kept_accuracy": [0.05, 0.10, 0.15, 0.20],
    "missed_fixes": [0.01, 0.02, 0.03, 0.05],
}

RISK = {"missed_errors": "missed_errors", "kept_accuracy": "kept_error", "missed_fixes": "missed_fixes"}
DELTA = 0.10
GRID = np.arange(1, 101) / 100
STEP_GRID = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1])
SEEDS = [0, 1, 2]
SPLIT_SEED = 0
PIPELINE_TEST = 0.2
PIPELINE_SEED = 1000


def load_set(features, runs):
    df = pd.read_csv(features)
    assert (df["idx"] == np.arange(len(df))).all(), "the feature table isn't in idx order"
    marks = {}
    for name in ["qwen7b", "qwen32b"]:
        rows = load_jsonl(f"{runs}_{name}_check.jsonl")
        assert [r["question_id"] for r in rows] == df["question_id"].tolist(), f"{name} doesn't match the feature table"
        marks[name] = np.array([r["samples"][0]["correct"] for r in rows])

    small, large = marks["qwen7b"], marks["qwen32b"]
    assert (small == 1 - df["label_a"]).all() and (df["label_b"] == (1 - small) * large).all(), "labels don't match the checks"
    return df, small, large


def frozen(name, seed):
    target, clf, step, settings = FROZEN[name]
    est, _ = model(clf, seed)
    est.set_params(**settings)
    return est, feature_sets("e3", [])[step], TARGETS[target]


def oof_scores(train, name, seed):
    est, cols, label = frozen(name, seed)
    X, y = prepare(train, cols), train[label].to_numpy(dtype=int)
    scores = np.zeros(len(y))
    folds = np.zeros(len(y), dtype=int)
    
    for fold, (fit, held) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)):
        est.fit(X[fit], y[fit])
        scores[held] = est.predict_proba(X[held])[:, 1]
        folds[held] = fold

    return scores, folds


def fit_score(train, test, name):
    est, cols, label = frozen(name, 0)
    est.fit(prepare(train, cols), train[label].to_numpy(dtype=int))
    return est.predict_proba(prepare(test, cols))[:, 1]


#[0, 1]
def agreement_scores(agree, tiebreak):
    u = 1 - (tiebreak + 0.5) / len(tiebreak)
    return (5 - agree + u) / 6, (5 - agree) / 5


# kept count and kept loss at each cutoff
def kept_sums(score, loss, cutoffs):
    order = np.argsort(score, kind="stable")
    kept = np.searchsorted(score[order], cutoffs, side="left")
    return kept, np.concatenate([[0], np.cumsum(loss[order])])[kept]


def crc_cutoff(score, loss, alpha):
    cands = np.append(np.unique(score), np.inf)
    _, kept_loss = kept_sums(score, loss, cands)
    ok = kept_loss + 1 <= alpha * (len(score) + 1)
    return cands[ok][-1] if ok.any() else -np.inf


def ltt_cutoff(score, wrong, alpha, delta, grid):
    kept, kept_wrong = kept_sums(score, wrong, grid)
    p = np.where(kept > 0, binom.cdf(kept_wrong, np.maximum(kept, 1), alpha), 1.0)
    ok = p <= delta / len(grid)
    return grid[ok][-1] if ok.any() else -np.inf


# cutoff for one target and level from a calibration set
def calibrate(target, score, small, large, level, grid):
    if target == "missed_errors":
        return crc_cutoff(score, 1 - small, level)

    if target == "missed_fixes":
        return crc_cutoff(score, (1 - small) * large, level)

    return ltt_cutoff(score, 1 - small, level, DELTA, grid)


# what a cutoff does on a set of questions: shares are fractions, EX in %
def outcome(score, small, large, cutoff):
    kept = score < cutoff
    n_kept = int(kept.sum())
    return {
        "escalated": float(1 - kept.mean()),
        "missed_errors": float((kept & (small == 0)).mean()),
        "missed_fixes": float((kept & (small == 0) & (large == 1)).mean()),
        "kept_error": float((kept & (small == 0)).sum() / n_kept) if n_kept else 0.0,
        "routed_ex": float(100 * np.where(kept, small, large).mean()),
        "large_ex": float(100 * large.mean()),
    }


# cutoffs for every target and level from one calibration set, and their test-set outcomes
def evaluate(router, cal_score, cal_small, cal_large, test_score, test_small, test_large):
    grid = STEP_GRID if router == "agreement steps" else GRID
    rows = []
    
    for target, levels in LEVELS.items():
        for level in levels:
            cutoff = calibrate(target, cal_score, cal_small, cal_large, level, grid)
            o = outcome(test_score, test_small, test_large, cutoff)
            rows.append({
                "router": router,
                "target": target,
                "level": level,
                "cutoff": cutoff,
                "escalated": o["escalated"],
                "risk": o[RISK[target]],
                "violated": o[RISK[target]] > level,
                "routed_ex": o["routed_ex"],
                "large_ex": o["large_ex"],
            })

    return rows


# every router over the same random calibration/test splits
def run_splits(scores, small, large, splits):
    rows = []
    for j, (cal, test) in enumerate(splits):
        for router, score in scores.items():
            for row in evaluate(router, score[cal], small[cal], large[cal], score[test], small[test], large[test]):
                rows.append({"split": j, **row})

    return pd.DataFrame(rows)


# the full-model pipeline without a shift: calibrate on out-of-fold scores in a training part,
# then score the held-out questions with one model fit on that whole part
def pipeline_check(df, small, large, tiebreak, reps):
    n = len(df)
    n_test = round(PIPELINE_TEST * n)
    tied, steps = agreement_scores(df["agree_k5"].to_numpy(), tiebreak)
    rows = []
    
    for r in range(reps):
        perm = np.random.default_rng(PIPELINE_SEED + r).permutation(n)
        fit, test = perm[:-n_test], perm[-n_test:]
        part = df.iloc[fit].reset_index(drop=True)
        
        cal = {short: oof_scores(part, name, r)[0] for short, name in ROUTERS.items()}
        held = {short: fit_score(part, df.iloc[test], name) for short, name in ROUTERS.items()}
        cal |= {
            "agreement": tied[fit],
            "agreement steps": steps[fit]
        }
        held |= {
            "agreement": tied[test], 
            "agreement steps": steps[test]
        }
        
        for router in cal:
            for row in evaluate(router, cal[router], small[fit], large[fit], held[router], small[test], large[test]):
                rows.append({"rep": r, **row})

    return pd.DataFrame(rows)


# reliability table: equal-count bins by predicted probability, mean prediction vs. observed rate
def reliability(prob, y, bins=10):
    parts = np.array_split(np.argsort(prob, kind="stable"), min(bins, len(prob)))
    return pd.DataFrame({
        "bin": np.arange(len(parts)),
        "mean_prob": [prob[i].mean() for i in parts],
        "rate": [y[i].mean() for i in parts],
        "count": [len(i) for i in parts],
    })


# expected calibration error over equal-count bins
def ece(prob, y, bins=10):
    rel = reliability(prob, y, bins)
    return float((rel["count"] * (rel["mean_prob"] - rel["rate"]).abs()).sum() / len(y))


# raw probabilities plus Platt and isotonic versions, each fit on the other 4 folds
def cross_calibrated(prob, y, seed):
    x = logit(np.clip(prob, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    out = {
        "raw": prob, 
        "platt": np.zeros(len(y)), 
        "isotonic": np.zeros(len(y))
    }
    
    for fit, held in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(x, y):
        out["platt"][held] = LogisticRegression().fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
        out["isotonic"][held] = IsotonicRegression(out_of_bounds="clip").fit(prob[fit], y[fit]).predict(prob[held])

    return out


# per router, target and level: mean and std over seeds of each seed's split means
# plus how often something is kept, and whether the guarantee held
def summarise(rows):
    metrics = ["escalated", "risk", "violated", "routed_ex", "routed_minus_large", "kept_any", "risk_given_kept"]
    keys = ["router", "target", "level"]
    kept = rows["escalated"] < 1
    
    rows = rows.assign(
        routed_minus_large=rows["routed_ex"] - rows["large_ex"],
        violated=rows["violated"].astype(float),
        kept_any=kept.astype(float),
        risk_given_kept=rows["risk"].where(kept),
    )
    
    per_seed = rows.groupby(keys + ["seed"], sort=False).agg(**{m: (m, "mean") for m in metrics}, risk_se=("risk", lambda r: r.std(ddof=1) / np.sqrt(len(r))), splits=("risk", "size"))

    grouped = per_seed.groupby(keys, sort=False)
    out = grouped[metrics + ["risk_se"]].mean()
    for m in metrics:
        out[f"{m}_std"] = grouped[m].std(ddof=1).fillna(0.0)

    out["seeds"] = grouped.size()
    out["splits"] = grouped["splits"].first()
    out = out.reset_index()
    ltt = out["target"] == "kept_accuracy"
    out["met"] = np.where(ltt, out["violated"] <= DELTA, out["risk"] <= out["level"])
    return out


# one printed table per target
def show(summary, title):
    print(f"\n{title}")
    for target, g in summary.groupby("target", sort=False):
        print(f"\n{target}: router, level, escalated %, realized risk (Monte Carlo se), share of splits over the level, routed EX, routed - always-large, met, share of splits keeping anything, realized risk where something is kept")
        for r in g.to_dict("records"):
            print(
                f"{r['router']:16} {r['level']:.2f}  {100 * r['escalated']:6.2f} +- {100 * r['escalated_std']:.2f}"
                f"  {r['risk']:.4f} ({r['risk_se']:.4f})  {r['violated']:.3f}  {r['routed_ex']:6.2f}  {r['routed_minus_large']:+6.2f}"
                f"  {str(r['met']):5}  {r['kept_any']:.3f}  {r['risk_given_kept']:.4f}"
            )


def setting1(args):
    for path in [args.features, args.runs]:
        assert not any(w in path for w in ["test", "minidev", "unseen"]), "setting 1 only reads training files"

    df, small, large = load_set(args.features, args.runs)
    n = len(df)
    tiebreak = np.random.default_rng(TIE_SEED).permutation(n)
    tied, steps = agreement_scores(df["agree_k5"].to_numpy(), tiebreak)
    rng = np.random.default_rng(SPLIT_SEED)
    splits = [(p[:n // 2], p[n // 2:]) for p in (rng.permutation(n) for _ in range(args.splits))]

    frames, oof = [], {}
    for seed in SEEDS:
        scores = {short: oof_scores(df, name, seed)[0] for short, name in ROUTERS.items()}
        oof |= {(short, seed): score for short, score in scores.items()}
        if seed == SEEDS[0]:
            scores |= {"agreement": tied, "agreement steps": steps}

        frames.append(run_splits(scores, small, large, splits).assign(seed=seed))
        print(f"seed {seed}: {len(splits)} splits done", flush=True)

    rows = pd.concat(frames, ignore_index=True)
    summary = summarise(rows)
    rows.to_csv(f"{args.out}_s1_splits.csv", index=False)
    summary.round(6).to_csv(f"{args.out}_s1_summary.csv", index=False)
    show(summary, f"setting 1: {len(splits)} random {n // 2}/{n - n // 2} splits of the training questions, out-of-fold scores, seeds {SEEDS}")
    print(f"\nsaved {args.out}_s1_splits.csv and {args.out}_s1_summary.csv")

    pipe = pipeline_check(df, small, large, tiebreak, args.reps)
    pipe_summary = summarise(pipe.assign(seed=0))
    pipe.to_csv(f"{args.out}_s1_pipeline.csv", index=False)
    pipe_summary.round(6).to_csv(f"{args.out}_s1_pipeline_summary.csv", index=False)
    n_test = round(PIPELINE_TEST * n)
    show(pipe_summary, f"pipeline check: {args.reps} repetitions, calibrated on out-of-fold scores within {n - n_test} questions, tested on one model's scores for the other {n_test}")
    print(f"\nsaved {args.out}_s1_pipeline.csv and {args.out}_s1_pipeline_summary.csv")

    # are the out-of-fold probabilities calibrated? each router against its own label
    calib, rel = [], []
    for (short, seed), prob in oof.items():
        label = TARGETS[FROZEN[ROUTERS[short]][0]]
        y = df[label].to_numpy()
        for method, p in cross_calibrated(prob, y, seed).items():
            calib.append({
                "router": short, 
                "label": label, 
                "method": method, 
                "seed": seed, 
                "ece": ece(p, y),
                "brier": float(((p - y) ** 2).mean())
            })
            rel.append(reliability(p, y).assign(router=short, method=method, seed=seed))

    calib = pd.DataFrame(calib)
    calib.round(6).to_csv(f"{args.out}_calibration.csv", index=False)
    rel = pd.concat(rel)[["router", "method", "seed", "bin", "mean_prob", "rate", "count"]]
    rel.round(6).to_csv(f"{args.out}_reliability.csv", index=False)
    
    print("\ncalibration of the out-of-fold probabilities (mean +- std over seeds): ECE, Brier")
    for (short, label, method), g in calib.groupby(["router", "label", "method"], sort=False):
        print(f"{short} vs {label:8} {method:9} {g['ece'].mean():.4f} +- {g['ece'].std():.4f}  {g['brier'].mean():.4f} +- {g['brier'].std():.4f}")

    print(f"saved {args.out}_calibration.csv and {args.out}_reliability.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", type=int, choices=[1], required=True, help="1: calibrate and test within the training questions")
    ap.add_argument("--features", default="outputs/features_train.csv", help="the training feature table")
    ap.add_argument("--runs", default="outputs/train", help="start of the training run file names")
    ap.add_argument("--splits", type=int, default=1000, help="random calibration/test splits")
    ap.add_argument("--reps", type=int, default=200, help="repetitions of the pipeline check")
    ap.add_argument("--out", default="outputs/e7", help="start of the output file names")
    args = ap.parse_args()
    setting1(args)


if __name__ == "__main__":
    main()
