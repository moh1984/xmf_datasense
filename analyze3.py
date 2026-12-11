"""Summaries and corrected resampled t-tests for the robustness checks (exp3.py). Usage: python analyze3.py [res3_10s.json]"""
import json, sys
import numpy as np
from scipy import stats

import os
res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results3", "res3_10s.json")))
F = list(res["folds"].values())
RATIO = 0.254  # mean n_test / n_train of the P1 splits (same folds and purging as exp2)
print(f"splits: {len(F)}")


def get(f, m, met, sub):
    return (f[m]["later"] if sub else f[m])[met]


def summ(m, sub=False):
    return {k: (np.mean([get(f, m, k, sub) for f in F]), np.std([get(f, m, k, sub) for f in F])) for k in ("macro_f1", "mcc", "fpr", "fnr", "acc")}


def tt(a, b, met, sub=False):
    d = np.array([get(f, a, met, sub) - get(f, b, met, sub) for f in F]); n = len(d)
    se = np.sqrt((1 / n + RATIO) * np.var(d, ddof=1)); t = d.mean() / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), n - 1); h = stats.t.ppf(.975, n - 1) * se
    better = (d > 0).sum() if met in ("macro_f1", "mcc", "acc") else (d < 0).sum()
    return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] p={p:.3f} ({better}/{n})"


models = [k for k, v in F[0].items() if isinstance(v, dict)]
for sub in (False, True):
    print("\n== " + ("LATER WINDOWS (position >= 2)" if sub else "ALL TEST WINDOWS") + " ==")
    for m in models:
        s = summ(m, sub)
        print(f"{m:32s} mF1={s['macro_f1'][0]:.4f}±{s['macro_f1'][1]:.4f} MCC={s['mcc'][0]:.4f}±{s['mcc'][1]:.4f} "
              f"FPR={s['fpr'][0]*100:.2f}% FNR={s['fnr'][0]*100:.2f}%")
    for a, b in [("XMF fixed [base]", "Expert A only"), ("XMF fixed [stride]", "Expert A only"),
                 ("XMF fixed [nan]", "Expert A only"), ("XMF fixed [stride_nan]", "Expert A only"),
                 ("XMF fixed [stride]", "XMF fixed [base]"), ("XMF fixed [nan]", "XMF fixed [base]"),
                 ("Expert B only [base]", "Expert A only"), ("XMF fixed [base]", "Expert B only [base]"),
                 ("Expert B only [stride]", "Expert A only"), ("XMF fixed [stride]", "Expert B only [stride]"),
                 ("XGBoost + temporal [base]", "XGBoost"), ("XGBoost + temporal [stride]", "XGBoost"),
                 ("XMF fixed [base]", "XGBoost"), ("XMF fixed [stride]", "XGBoost")]:
        print(f"  {a} − {b}")
        for met in ("macro_f1", "mcc", "fpr", "fnr"):
            print(f"      {met:8s} {tt(a, b, met, sub)}")
