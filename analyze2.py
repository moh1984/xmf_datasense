"""Analyse exp2 results: means, corrected repeated-CV t-tests, nested choices, threshold curves."""
import json, glob, os, sys
import numpy as np
from scipy import stats

R2 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results2")


def load(tag):
    p = os.path.join(R2, f"res2_{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def models_of(res):
    f0 = next(iter(res["folds"].values()))
    return [k for k, v in f0.items() if isinstance(v, dict) and "macro_f1" in v]


def summary(res, metrics=("acc", "macro_f1", "weighted_f1", "mcc", "fpr", "fnr", "latency_us")):
    out = {}
    for m in models_of(res):
        rows = [f[m] for f in res["folds"].values() if m in f]
        out[m] = {c: ((None, None) if any(r[c] is None for r in rows) else
                      (float(np.mean([r[c] for r in rows])), float(np.std([r[c] for r in rows])))) for c in metrics}
        out[m]["n"] = len(rows)
        out[m]["pc"] = np.mean([r["per_class_f1"] for r in rows], 0).tolist()
    return out


def corrected_ttest(res, a, b, metric):
    """Nadeau & Bengio corrected resampled t-test over all (repetition, fold) pairs."""
    F = list(res["folds"].values())
    d = np.array([f[a][metric] - f[b][metric] for f in F])
    n = len(d)
    ratio = np.mean([f["n_test"] / f["n_train"] for f in F])
    var = np.var(d, ddof=1)
    se = np.sqrt((1 / n + ratio) * var)
    t = d.mean() / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), n - 1)
    half = stats.t.ppf(0.975, n - 1) * se
    return dict(mean=float(d.mean()), ci=(float(d.mean() - half), float(d.mean() + half)), p=float(p),
                wins=int((d > 0).sum()), n=n)


def holm(ps):
    """Holm step-down adjusted p-values (Holm 1979)."""
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


TABLE6 = [("XMF (nested selection)", "XGBoost"), ("XMF (nested selection)", "XGBoost + temporal context"),
          ("XMF (nested selection)", "Early-fusion LightGBM (default)"), ("XMF (nested selection)", "RF"),
          ("XMF (fixed config)", "XMF without temporal expert"), ("XMF (fixed config)", "XMF network only"),
          ("XGBoost + temporal context", "XGBoost")]


def table6(res):
    """The 28 paired tests of Table 6 with Holm-adjusted p-values over the whole family."""
    tests = [(a, b, met, corrected_ttest(res, a, b, met)) for a, b in TABLE6 for met in ("macro_f1", "mcc", "fnr", "fpr")]
    adj = holm([t[3]["p"] for t in tests])
    return [(a, b, met, r, float(q)) for (a, b, met, r), q in zip(tests, adj)]


def curves(tag, names_model, rep="r0"):
    files = sorted(glob.glob(os.path.join(R2, f"probs_{tag}", f"{rep}f*.npz")))
    if not files: return None
    out = {}
    for nm in names_model:
        Y, P = [], []
        for f in files:
            z = np.load(f); key = nm.replace(" ", "_")
            if key not in z: continue
            Y.append(z["y"]); P.append(z[key])
        y = np.concatenate(Y); p = np.concatenate(P)
        ben = y == 0  # benign is class 0 whenever present (exp2.py puts it first); curves() is not called otherwise
        taus = np.unique(np.concatenate([np.linspace(0, 1, 401), np.quantile(p[:, 0], np.linspace(0, 1, 401))]))
        pts = []
        for tau in taus:
            pred_benign = p[:, 0] >= tau
            fpr = float((~pred_benign[ben]).mean()); fnr = float(pred_benign[~ben].mean())
            pts.append((float(tau), fpr, fnr))
        pts = np.array(pts)
        def fnr_at(target):
            ok = pts[pts[:, 1] <= target]
            return float(ok[:, 2].min()) if len(ok) else None
        default = (float((p.argmax(1)[ben] != 0).mean()), float((p.argmax(1)[~ben] == 0).mean()))
        out[nm] = dict(fnr_at_fpr={str(t): fnr_at(t) for t in (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)},
                       default=default, curve=pts[:, 1:].tolist(), n=int(len(y)))
    return out


if __name__ == "__main__":
    for tag in ["10s_nested", "10s_attackonly", "1s"]:
        res = load(tag)
        if not res: continue
        print(f"\n######## {tag}  folds={len(res['folds'])}  meta={ {k: v for k, v in res['meta'].items() if k != 'files'} }")
        S = summary(res)
        names = res["meta"]["classes"]
        has_benign = "benign" in names
        rates = ("fpr", "fnr") if has_benign else ()
        for m, v in sorted(S.items(), key=lambda kv: -kv[1]["macro_f1"][0]):
            fr = f" FPR={v['fpr'][0]:.4f} FNR={v['fnr'][0]:.4f}" if has_benign else ""
            print(f"{m:34s} n={v['n']:2d} mF1={v['macro_f1'][0]:.4f}±{v['macro_f1'][1]:.4f} MCC={v['mcc'][0]:.4f}±{v['mcc'][1]:.4f} "
                  f"acc={v['acc'][0]:.4f}{fr} lat={v['latency_us'][0]:.1f}")
        base = "XMF (nested selection)" if "XMF (nested selection)" in S else "XMF (fixed config)"
        for other in ["XGBoost", "XGBoost + temporal context", "RF", "Early-fusion LightGBM (default)", "XMF network only", "XMF without temporal expert"]:
            if other not in S: continue
            for met in ["macro_f1", "mcc", *rates]:
                r = corrected_ttest(res, base, other, met)
                print(f"  {base} - {other:32s} {met:8s} diff={r['mean']:+.4f} CI95=[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.3f} wins={r['wins']}/{r['n']}")
        # one-component comparisons (Table 6, lower block)
        for a_, b_ in [("XMF (fixed config)", "XMF without temporal expert"), ("XMF (fixed config)", "XMF network only"),
                       ("XGBoost + temporal context", "XGBoost")]:
            if base == a_ or a_ not in S or b_ not in S: continue
            for met in ["macro_f1", "mcc", *rates]:
                r = corrected_ttest(res, a_, b_, met)
                print(f"  {a_} - {b_:32s} {met:8s} diff={r['mean']:+.4f} CI95=[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.3f} wins={r['wins']}/{r['n']}")
        if tag == "10s_nested":
            print("  Table 6 with Holm-adjusted p-values (family of 28 tests):")
            T6 = table6(res)
            for a_, b_, met, r, q in T6:
                print(f"    {a_} - {b_:32s} {met:8s} diff={r['mean']:+.4f} p={r['p']:.4f} p_holm={q:.4f}")
            json.dump([dict(a=a_, b=b_, metric=met, diff=r["mean"], ci=r["ci"], p=r["p"], p_holm=q, wins=r["wins"])
                       for a_, b_, met, r, q in T6], open(os.path.join(R2, "table6_holm.json"), "w"), indent=1)
        if "XMF (nested selection)" in S:
            ch = [f.get("nested_choice") for f in res["folds"].values()]
            print("nested choices:", {c: ch.count(c) for c in set(ch)})
        purged = [f["n_purged"] for f in res["folds"].values()]; print("purged rows per fold:", min(purged), max(purged))
        for m in ["XMF (fixed config)", "XGBoost"]:
            fw = [f[m].get("acc_first_window") for f in res["folds"].values()]
            lw = [f[m].get("acc_later_windows") for f in res["folds"].values()]
            nfw = [f[m].get("n_first_window") for f in res["folds"].values()]
            print(f"  {m} first-window acc={np.mean(fw):.4f} later={np.mean(lw):.4f} n_first≈{np.mean(nfw):.0f}")
        print("per-class F1:", names)
        for m in [base, "XGBoost", "XMF network only"]:
            if m in S: print(f"  {m:28s}", np.round(S[m]["pc"], 3).tolist())
        C = curves(tag, ["XMF (fixed config)", "XGBoost", "RF"]) if has_benign else None
        if C:
            for m, v in C.items():
                print(f"  curve {m:22s} default FPR/FNR={v['default'][0]:.4f}/{v['default'][1]:.4f}  FNR@FPR:", {k: (round(x, 4) if x is not None else None) for k, x in v["fnr_at_fpr"].items()})
            json.dump(C, open(os.path.join(R2, f"curves_{tag}.json"), "w"))
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in S.items()}, open(os.path.join(R2, f"summary_{tag}.json"), "w"))
