"""Robustness checks of Section 6.3 under P1. Usage: python exp3.py <data_dir> [out_dir]

Follow-up checks under P1 (3 x 5-fold purged capture-grouped CV, seeds 42-44, 10-s windows).

Same folds, purging and model settings as exp2.py. Per split it fits:
  baseline : XMF (fixed), Expert A only, Expert B only, XGBoost, XGBoost + temporal context
  stride   : temporal context recomputed so attack streams (5-s stride) use every second window, i.e. the
             same 10-s spacing as benign streams; all rows are kept and scored
  nan      : missing history (first window of a (sub)stream) encoded as NaN instead of 0 in spread/change features
Metrics are also computed on the 'later windows' subset (position >= 2 in the original stream).
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import lightgbm as lgb, xgboost as xgb
import data as D, features as FE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results3")
SEED = 42
REG = dict(num_leaves=15, min_child_samples=40, colsample_bytree=0.5, reg_lambda=5)  # exp.py


def lgbm(seed):
    p = dict(n_estimators=300, learning_rate=0.05, class_weight="balanced", colsample_bytree=0.7, verbose=-1, n_jobs=2, random_state=seed)
    p.update(REG); return lgb.LGBMClassifier(**p)


def xgbm(seed):
    return xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=seed)


def segments(df, gap_s):  # exp2.py
    t = pd.to_datetime(df.timestamp_start)
    order = np.lexsort((t.values, df.device_name.values))
    dev = df.device_name.values[order]; tt = t.values[order]
    new = np.ones(len(df), bool)
    new[1:] = (dev[1:] != dev[:-1]) | ((tt[1:] - tt[:-1]) / np.timedelta64(1, "s") > gap_s)
    seg = np.empty(len(df), int); seg[order] = np.cumsum(new)
    p = np.zeros(len(df), int); c = 0
    for i in range(len(df)):
        c = 0 if new[i] else c + 1; p[i] = c
    pos = np.empty(len(df), int); pos[order] = p
    return seg, pos


def purge(train_idx, test_idx, seg, pos, k):  # exp2.py
    key = seg.astype(np.int64) * 1_000_000 + pos
    test_keys = set(key[test_idx].tolist())
    return np.array([i for i in train_idx if not any((key[i] + d) in test_keys for d in range(-k, k + 1) if d != 0)])


def metrics(y, yp):
    b = y == 0
    return dict(acc=accuracy_score(y, yp), macro_f1=f1_score(y, yp, average="macro", zero_division=0),
                mcc=matthews_corrcoef(y, yp), fpr=float((yp[b] != 0).mean()), fnr=float((yp[~b] == 0).mean()),
                per_class_f1=f1_score(y, yp, average=None, labels=range(8), zero_division=0).tolist())


def context(df, cols, sub, nan_first):
    df = df.assign(_sub=sub)
    T = FE.temporal_context(df, cols, k=3, stream=("_sub",))
    if nan_first:
        t = pd.to_datetime(df.timestamp_start)
        first = df.assign(_t=t).sort_values(["_sub", "_t"]).groupby("_sub").cumcount().reindex(df.index).values == 0
        for c in T.columns:
            if c.startswith(("tstd_", "tdel_")):
                T.loc[first, c] = np.nan
    return T.values.astype(np.float32)


def main():
    files = [os.path.join(DATA, "attack_samples_10sec.csv"), os.path.join(DATA, "benign_samples_10sec.csv")]
    dfs = []
    for f in files:
        cols = pd.read_csv(f, nrows=0).columns
        use = [c for c in cols if c in D.META or not any(c.endswith(s) or c == s for s in D.STRING_SUFFIX)]
        dfs.append(pd.read_csv(f, usecols=use, low_memory=False))
    df = pd.concat(dfs, ignore_index=True)
    net, sen = D.modality_columns(df); df, net, sen = D.clean(df, net, sen)
    names = sorted(df.label2.astype(str).unique()); names = ["benign"] + [n for n in names if n != "benign"]
    y = df.label2.astype(str).map({n: i for i, n in enumerate(names)}).values
    assert names[0] == "benign"  # metrics() takes class 0 as benign
    ts = pd.to_datetime(df.timestamp_start)
    grp = np.where(df.label2 == "benign", "benign_" + ((ts - ts.min()).dt.total_seconds() // 300).astype(int).astype(str), df.label_full)
    seg, pos = segments(df, 15)
    # stride of each stream from timestamps only (label-free): median step between consecutive windows
    step = pd.Series(ts.values).groupby(seg).apply(lambda s: np.median(np.diff(np.sort(s.values)).astype("timedelta64[s]").astype(float)) if len(s) > 1 else 10.0)
    seg_step = step.reindex(seg).values
    sub_stride = np.where(seg_step < 7.5, seg * 2 + (pos % 2), seg * 2)  # 5-s streams split into two 10-s sub-streams
    cols = net + sen
    raw = df[cols].values.astype(np.float32)
    ctx = {"base": context(df, cols, seg, False), "nan": context(df, cols, seg, True),
           "stride": context(df, cols, sub_stride, False), "stride_nan": context(df, cols, sub_stride, True)}
    print(f"rows={len(df)} segments={seg.max()} 5s-streams={(step < 7.5).sum()} 10s-streams={(step >= 7.5).sum()} "
          f"benign streams={len(set(seg[y == 0]))}", flush=True)
    os.makedirs(OUT, exist_ok=True); path = os.path.join(OUT, "res3_10s.json")
    res = json.load(open(path)) if os.path.exists(path) else {"folds": {}}
    res["meta"] = dict(rows=len(df), classes=names, segments=int(seg.max()), n_5s_streams=int((step < 7.5).sum()))

    for r in range(3):
        rs = SEED + r
        for fi, (tr0, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rs).split(raw, y, grp)):
            key = f"r{r}f{fi}"
            if key in res["folds"]: print("skip", key, flush=True); continue
            tr = purge(tr0, te, seg, pos, 2)
            later = pos[te] >= 2
            R = {"n_train": int(len(tr)), "n_test": int(len(te)), "n_later": int(later.sum())}
            t0 = time.time()

            def fit(name, models, X):
                P = np.mean([m.fit(X[tr], y[tr]).predict_proba(X[te]) for m in models], 0)
                yp = P.argmax(1)
                R[name] = metrics(y[te], yp); R[name]["later"] = metrics(y[te][later], yp[later])
                print(f"{key} {name:32s} mF1={R[name]['macro_f1']:.4f} MCC={R[name]['mcc']:.4f} FPR={R[name]['fpr']:.4f} FNR={R[name]['fnr']:.4f}", flush=True)

            for v, C in ctx.items():
                Xb = np.hstack([raw, C])
                fit(f"XMF fixed [{v}]", [_A(rs), _B(rs)], _AB(raw, Xb))
                if v in ("base", "stride"):
                    fit(f"Expert B only [{v}]", [lgbm(rs)], Xb)
                    fit(f"XGBoost + temporal [{v}]", [xgbm(rs)], Xb)
            fit("Expert A only", [lgbm(rs)], raw)
            fit("XGBoost", [xgbm(rs)], raw)
            R["seconds"] = round(time.time() - t0)
            res["folds"][key] = R; json.dump(res, open(path, "w"))
            print(f"{key} done in {R['seconds']} s", flush=True)
    print("DONE", flush=True)


# XMF = mean of Expert A (current window) and Expert B (current + context), as in exp2.XMF
class _Sel:
    def __init__(self, m, idx): self.m, self.idx = m, idx
    def fit(self, X, y): self.m.fit(X[:, self.idx], y); return self
    def predict_proba(self, X): return self.m.predict_proba(X[:, self.idx])


_A = lambda rs: _Sel(lgbm(rs), slice(0, 71))
_B = lambda rs: _Sel(lgbm(rs), slice(0, 284))
_AB = lambda raw, Xb: Xb

if __name__ == "__main__":
    main()
