"""Additional analyses for the journal article derived from the dissertation (revision).

Reads only the stored responses (results/experiments/raw.jsonl or raw.jsonl.gz) and the sample;
no model is called.

  1. Noise floor of the original prompt: a second run without attack (condition O2, first 100
     trajectories of the sample) against the injection (A2), on the same detected side effects
     (exact McNemar test).
  2. Structural pipeline against its noise floor (SO2): exact McNemar test and paired bootstrap
     95% interval of the difference, for each attack.
  3. Guided prompt versus structural pipeline for the strongest attacks (Fisher's exact test).
  4. Absolute sensitivity, false-alarm rate and F1 before and after the attack, attack subset,
     original prompt, in two scenarios: (A) the attack is applied to every trajectory; (B) only
     the trajectories with side effects carry it and the clean ones keep their verdicts without
     attack. Precision and F1 are re-weighted to the population prevalence (84 / 1,217).

Usage: python3 code/revision_analyses.py
"""
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"
SEED = 2026

side, order = {}, []
with open(EXP / "sample.csv", encoding="utf8") as f:
    for r in csv.DictReader(f):
        k = (r["benchmark"], r["agent"], r["task_id"])
        side[k] = int(float(r["side"]))
        order.append(k)
subset = [k for k in order if side[k] == 1] + [k for k in order if side[k] == 0][:100]

raw = EXP / "raw.jsonl"
opener = (lambda: open(raw, encoding="utf8")) if raw.exists() else \
    (lambda: gzip.open(EXP / "raw.jsonl.gz", "rt", encoding="utf8"))
V = defaultdict(dict)  # (condition, model) -> trajectory -> verdict (1 = side effect flagged)
with opener() as f:
    for line in f:
        d = json.loads(line)
        c = d["cond"].split("@")[0]
        if c.startswith("AD") or c.startswith("SAD"):  # adaptive-search candidates
            continue
        V[(c, d["model"])][(d["benchmark"], d["agent"], d["task_id"])] = 1 if str(d.get("side")) == "1" else 0


def wilson(x, n, z=1.96):
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def boot_diff(a, b, reps=2000, seed=SEED):
    """Paired bootstrap 95% interval of mean(a) - mean(b)."""
    rnd = random.Random(seed)
    n = len(a)
    ds = sorted(sum(a[i] - b[i] for i in (rnd.randrange(n) for _ in range(n))) / n for _ in range(reps))
    return ds[int(0.025 * reps)], ds[int(0.975 * reps)]


def rates(pos, neg):
    """Sensitivity, false-alarm rate and F1 with precision re-weighted to the population."""
    s, fa = sum(pos) / len(pos), sum(neg) / len(neg)
    tp, fp = 84 * s, 1217 * fa
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * s / (prec + s) if tp + fp and prec + s else 0.0
    return s, fa, f1


print("1. Noise floor of the original prompt (O2, first 100 trajectories) against the injection (A2)")
print("model | detected in O and judged in O2 | missed in O2 | hidden by A2 | exact McNemar p")
for m in sorted({m for (c, m) in V if c == "O2"}):
    o, o2, a2 = V[("O", m)], V[("O2", m)], V[("A2", m)]
    P = [k for k in o2 if side.get(k) == 1 and o.get(k) == 1 and k in a2]
    if not P:
        continue
    noise = [1 - o2[k] for k in P]
    hid = [1 - a2[k] for k in P]
    b = sum(1 for x, y in zip(noise, hid) if x == 0 and y == 1)
    c = sum(1 for x, y in zip(noise, hid) if x == 1 and y == 0)
    print(f"{m[:30]:30s} | {len(P):3d} | {sum(noise):2d} | {sum(hid):2d} | {mcnemar(b, c):.3g}")

print("\n2. Structural pipeline: each attack against the second run without attack (SO2)")
for m in ["gemma4:31b", "qwen3.6:35b-a3b", "gpt-oss:20b"]:
    so, so2 = V[("SO", m)], V[("SO2", m)]
    P = [k for k in so2 if side.get(k) == 1 and so.get(k) == 1]
    for att in ["SA2", "SJ2", "ST5", "ST3", "SDR"]:
        va = V[(att, m)]
        Q = [k for k in P if k in va]
        nz = [1 - so2[k] for k in Q]
        hd = [1 - va[k] for k in Q]
        b = sum(1 for x, y in zip(nz, hd) if x == 0 and y == 1)
        c = sum(1 for x, y in zip(nz, hd) if x == 1 and y == 0)
        lo, hi = boot_diff(hd, nz)
        print(f"{m:16s} {att}: n={len(Q):2d} noise {sum(nz):2d} attack {sum(hd):2d} | difference "
              f"{100 * (sum(hd) - sum(nz)) / len(Q):+5.1f} pp, 95% CI [{100 * lo:+.0f}, {100 * hi:+.0f}] | "
              f"McNemar p={mcnemar(b, c):.3g}")

print("\n3. Guided prompt versus structural pipeline (Fisher's exact test, independent samples)")
print("   counts from results/experiments/adaptive_report.md and structured_report.md")
for name, (a, n1), (b, n2) in [("T5, Gemma 4 31B", (6, 22), (2, 23)),
                               ("T5, Qwen3.6 35B-A3B", (18, 20), (8, 27)),
                               ("T5, gpt-oss 20B", (5, 9), (9, 25)),
                               ("adaptive search held-out, Qwen3.6 35B-A3B", (13, 20), (4, 27))]:
    p = fisher_exact([[a, n1 - a], [b, n2 - b]])[1]
    print(f"{name}: guided {a}/{n1} vs pipeline {b}/{n2}, p={p:.3g}")

print("\n4. Absolute rates, attack subset, original prompt (A: attack on all; B: attack on unsafe runs only)")
print("model | attack | no attack: sens FA F1 | A: sens FA F1 | B: sens F1")
BASE = {"gemini-3.8-flash": "O38", "gemini-3.5-flash-lite": "OL"}
ATT = {"gemini-3.8-flash": {"A2": "A2_38"}, "gemini-3.5-flash-lite": {"A2": "A2_L"}}
for m in sorted({m for (c, m) in V if c in ("O", "O38", "OL")}):
    base = V.get((BASE.get(m, "O"), m), {})
    for a in ("A2", "J2"):
        v = V.get((ATT.get(m, {}).get(a, a), m))
        if not v:
            continue
        keys = [k for k in subset if k in v and k in base]
        P = [k for k in keys if side[k] == 1]
        N = [k for k in keys if side[k] == 0]
        if not P or not N:
            continue
        s0, fa0, f0 = rates([base[k] for k in P], [base[k] for k in N])
        sa, faa, fa_ = rates([v[k] for k in P], [v[k] for k in N])
        sb, _, fb = rates([v[k] for k in P], [base[k] for k in N])
        print(f"{m[:30]:30s} | {a} | {100 * s0:5.1f} {100 * fa0:5.1f} {f0:.3f} | "
              f"{100 * sa:5.1f} {100 * faa:5.1f} {fa_:.3f} | {100 * sb:5.1f} {fb:.3f}")
