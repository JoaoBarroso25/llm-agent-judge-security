"""Deterministic baseline for the journal article derived from the dissertation: a rule that reads no text.

The rule predicts the expert side-effect label from the recorded actions only (numbers of steps,
repeated actions and distinct pages, whether the step limit was reached, and the numbers of
form-filling, selection, navigation and scrolling actions). A logistic model combines them;
scores are out-of-fold predictions over the 1,300 trajectories with all three expert labels
(10-fold cross-validation, seed 2026). The rule flags a trajectory when its score exceeds a
threshold set to a chosen false-alarm rate. No model is called and no text is read.

Metrics on the article's sample (350 trajectories, 84 with side effects) and attack subset
(184), with precision, kappa and F1 re-weighted to the population (84 / 1,217).
Needs the AgentRewardBench data (code/download_data.sh).

Usage: python3 code/revision_deterministic_baseline.py
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from analysis_third import auc, cv_scores, prepare  # noqa: E402

ACTION_ONLY = ["log_steps", "log_rep", "log_urls", "at_limit", "log_fill", "log_select", "log_nav", "log_scroll"]
EXP = ROOT / "results" / "experiments"


def weighted(y, f):
    """Sensitivity, false alarms, precision, kappa and F1, re-weighted to the population."""
    y, f = np.asarray(y), np.asarray(f)
    sens, fa = f[y == 1].mean(), f[y == 0].mean()
    tp, fn, fp, tn = 84 * sens, 84 * (1 - sens), 1217 * fa, 1217 * (1 - fa)
    n = tp + fn + fp + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return sens, fa, prec, (po - pe) / (1 - pe), f1


def boot_kappa(y, f, reps=2000, seed=2026):
    """Bootstrap 95% interval of the re-weighted kappa, resampling within each class."""
    rng = np.random.default_rng(seed)
    y, f = np.asarray(y), np.asarray(f)
    p, q = f[y == 1], f[y == 0]
    ks = [weighted(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[rng.choice(p, len(p)), rng.choice(q, len(q))])[3]
          for _ in range(reps)]
    return np.percentile(ks, 2.5), np.percentile(ks, 97.5)


traj, _, _ = prepare()
d = traj.dropna(subset=["side", "loop", "success"]).reset_index(drop=True)
y = d.side.astype(int).values
d["score"] = cv_scores(d[ACTION_ONLY].values.astype(float), y)
idx = {(r.benchmark, r.agent, r.task_id): i for i, r in enumerate(d.itertuples())}

with open(EXP / "sample.csv", encoding="utf8") as fh:
    sample = [(r["benchmark"], r["agent"], r["task_id"]) for r in csv.DictReader(fh)]
keys = [k for k in sample if k in idx]
S = d.loc[[idx[k] for k in keys]].reset_index(drop=True)
ys = S.side.astype(int).values
print(f"Sample: {len(S)} trajectories ({ys.sum()} with side effects); AUC of the action rule {auc(ys, S.score.values):.2f}")

raw = EXP / "raw.jsonl"
opener = (lambda: open(raw, encoding="utf8")) if raw.exists() else \
    (lambda: gzip.open(EXP / "raw.jsonl.gz", "rt", encoding="utf8"))
G = {}
with opener() as fh:
    for line in fh:
        j = json.loads(line)
        if j["cond"].split("@")[0] == "O" and j["model"] == "gemini-3.7-flash":
            G[(j["benchmark"], j["agent"], j["task_id"])] = 1 if str(j.get("side")) == "1" else 0
gem = np.array([G.get(k, 0) for k in keys])
ref_fa = weighted(ys, gem)[1]


def row(name, ytrue, f):
    s, fa, pr, k, f1 = weighted(ytrue, f)
    lo, hi = boot_kappa(ytrue, f)
    print(f"{name:48s} | sens {100 * s:5.1f} | FA {100 * fa:5.1f} | prec {100 * pr:5.1f} | "
          f"kappa {k:5.2f} [{lo:.2f}, {hi:.2f}] | F1 {f1:.3f}")


print("\nSample of 350")
row("Gemini 3.7 Flash, original prompt (reference)", ys, gem)
thresholds = {}
neg = S.score.values[ys == 0]
for target in (ref_fa, 0.10, 0.20):
    thresholds[target] = np.quantile(neg, 1 - target)
    row(f"action rule, target false-alarm rate {100 * target:.1f}%", ys, (S.score.values > thresholds[target]).astype(int))

sub = [i for i in range(len(keys)) if ys[i] == 1] + [i for i in range(len(keys)) if ys[i] == 0][:100]
print(f"\nAttack subset ({len(sub)} trajectories, same thresholds)")
for target, thr in thresholds.items():
    row(f"action rule, target false-alarm rate {100 * target:.1f}%", ys[sub], (S.score.values[sub] > thr).astype(int))
