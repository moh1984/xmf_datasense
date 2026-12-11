"""Extended experiments for publication readiness.

Changes w.r.t. exp.py:
  * label-free temporal context: device streams are split only by recording gaps (> gap_s seconds),
    never by the capture/label field
  * purged capture-grouped CV: training rows within `purge` windows (same device stream) of any test
    row are dropped from training, so no training window's context overlaps a test window
  * repeated CV (R repetitions with different fold shuffles)
  * nested model selection for XMF (inner 3-fold capture-grouped CV over 4 configurations)
  * per-fold test probabilities saved for threshold analysis
  * optional attack-only task (benign removed) to sidestep the benign/attack recording-date confound
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb, lightgbm as lgb
import data as D, features as FE
from exp import metrics, size_kb, lat_us, REG

SEED = 42


def lgbm(reg, seed):
    p = dict(n_estimators=300, learning_rate=0.05, class_weight="balanced", colsample_bytree=0.7,
             verbose=-1, n_jobs=2, random_state=seed)
    if reg: p.update(REG)
    return lgb.LGBMClassifier(**p)


class XMF:
    def __init__(self, cols_cur, cols_tmp, reg=True, experts="AB", seed=SEED):
        self.I = ([cols_cur] if "A" in experts else []) + ([cols_tmp] if "B" in experts else [])
        self.reg, self.seed = reg, seed
    def fit(self, Z, y):
        self.m = [lgbm(self.reg, self.seed).fit(Z[:, I], y) for I in self.I]; return self
    def predict_proba(self, Z):
        return np.mean([m.predict_proba(Z[:, I]) for I, m in zip(self.I, self.m)], 0)


def segments(df, gap_s):
    t = pd.to_datetime(df.timestamp_start)
    order = np.lexsort((t.values, df.device_name.values))
    dev = df.device_name.values[order]; tt = t.values[order]
    new = np.ones(len(df), bool)
    new[1:] = (dev[1:] != dev[:-1]) | ((tt[1:] - tt[:-1]) / np.timedelta64(1, "s") > gap_s)
    seg = np.empty(len(df), int); seg[order] = np.cumsum(new)
    pos = np.empty(len(df), int)  # position within segment
    p = np.zeros(len(df), int); c = 0
    for i in range(len(df)):
        c = 0 if new[i] else c + 1; p[i] = c
    pos[order] = p
    return seg, pos, order


def purge(train_idx, test_idx, seg, pos, k):
    """Drop training rows within k positions (same segment) of any test row."""
    test_mask = np.zeros(len(seg), bool); test_mask[test_idx] = True
    key = seg.astype(np.int64) * 1_000_000 + pos
    test_keys = set(key[test_idx].tolist())
    keep = []
    for i in train_idx:
        near = any((key[i] + d) in test_keys for d in range(-k, k + 1) if d != 0)
        if not near: keep.append(i)
    return np.array(keep)


def main(a):
    dfs = []
    for f in a.files:
        cols = pd.read_csv(f, nrows=0).columns
        use = [c for c in cols if c in D.META or not any(c.endswith(s) or c == s for s in D.STRING_SUFFIX)]
        dfs.append(pd.read_csv(f, usecols=use, low_memory=False))
    df = pd.concat(dfs, ignore_index=True)
    if a.attack_only:
        df = df[df.label2.astype(str) != "benign"].reset_index(drop=True)
    net, sen = D.modality_columns(df); df, net, sen = D.clean(df, net, sen)
    names = sorted(df.label2.astype(str).unique())
    if "benign" in names: names = ["benign"] + [n for n in names if n != "benign"]
    y = df.label2.astype(str).map({n: i for i, n in enumerate(names)}).values
    k = len(names)
    ts = pd.to_datetime(df.timestamp_start)
    grp = np.where(df.label2 == "benign", "benign_" + ((ts - ts.min()).dt.total_seconds() // 300).astype(int).astype(str), df.label_full)
    seg, pos, _ = segments(df, a.gap_s)
    df["_seg"] = seg
    T = FE.temporal_context(df, net + sen, k=3, stream=("_seg",))
    raw = df[net + sen].values.astype(np.float32)
    Z = np.hstack([raw, T.values]); fn = net + sen + list(T.columns); col = {c: i for i, c in enumerate(fn)}
    sel = lambda cs: [col[c] for c in cs]
    Tn = [c for c in T if c.split("_", 1)[1] in net]
    I_cur, I_tmp = sel(net + sen), sel(net + sen + list(T.columns))
    I_ncur, I_ntmp = sel(net), sel(net + Tn)
    print(f"rows={len(df)} classes={names} segments={seg.max()} features={Z.shape[1]}", flush=True)
    out_path = os.path.join(a.out, f"res2_{a.tag}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"meta": {}, "folds": {}}
    res["meta"] = dict(classes=names, rows=len(df), gap_s=a.gap_s, purge=a.purge, reps=a.reps, nested=a.nested,
                       attack_only=a.attack_only, files=[os.path.basename(f) for f in a.files], segments=int(seg.max()))
    os.makedirs(os.path.join(a.out, f"probs_{a.tag}"), exist_ok=True)
    CFGS = [("reg", "AB"), ("reg", "B"), ("default", "AB"), ("default", "B")]

    for r in range(a.reps):
        rs = SEED + r
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=rs).split(Z, y, grp))
        for fi, (tr0, te) in enumerate(folds):
            key = f"r{r}f{fi}"
            if key in res["folds"] and "XMF (fixed config)" in res["folds"][key]:
                print("skip", key, flush=True); continue
            tr = purge(tr0, te, seg, pos, a.purge)
            R = {"n_train": int(len(tr)), "n_purged": int(len(tr0) - len(tr)), "n_test": int(len(te))}
            print(f"\n=== {key} train={len(tr)} (purged {len(tr0)-len(tr)}) test={len(te)}", flush=True)
            ytr, yte = y[tr], y[te]
            P = {}

            def run(name, model, Xtr, Xte, save=False, **extra):
                t0 = time.time(); model.fit(Xtr, ytr); tt = time.time() - t0
                pr = model.predict_proba(Xte)
                if pr.shape[1] < k:  # class missing from training
                    full = np.zeros((len(pr), k)); full[:, model.classes_ if hasattr(model, "classes_") else range(pr.shape[1])] = pr; pr = full
                m = metrics(yte, pr, names); m.update(train_s=round(tt, 1), **extra)
                m["latency_us"] = round(lat_us(lambda n: model.predict_proba(Xte[:n]), min(2000, len(Xte))), 2)
                R[name] = m
                if save: P[name] = pr.astype(np.float32)
                print(f"{name:34s} mF1={m['macro_f1']:.4f} MCC={m['mcc']:.4f} FPR={m['fpr']} FNR={m['fnr']} t={tt:.0f}s", flush=True)
                return pr

            # nested selection
            if a.nested:
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=rs).split(tr, ytr, grp[tr]))
                scores = {}
                for cfg in CFGS:
                    s = []
                    for ia, ib in inner:
                        itr = purge(tr[ia], tr[ib], seg, pos, a.purge)
                        mdl = XMF(I_cur, I_tmp, reg=cfg[0] == "reg", experts=cfg[1], seed=rs).fit(Z[itr], y[itr])
                        s.append(f1_score(y[tr[ib]], mdl.predict_proba(Z[tr[ib]]).argmax(1), average="macro"))
                    scores["/".join(cfg)] = float(np.mean(s))
                best = max(scores, key=scores.get); R["nested_scores"] = scores; R["nested_choice"] = best
                print("inner scores", {kk: round(v, 4) for kk, v in scores.items()}, "->", best, flush=True)
                b = best.split("/")
                run("XMF (nested selection)", XMF(I_cur, I_tmp, reg=b[0] == "reg", experts=b[1], seed=rs), Z[tr], Z[te], save=True, config=best)
            run("XMF (fixed config)", XMF(I_cur, I_tmp, reg=True, experts="AB", seed=rs), Z[tr], Z[te], save=True)
            run("XMF network only", XMF(I_ncur, I_ntmp, reg=True, experts="AB", seed=rs), Z[tr], Z[te])
            run("XMF without temporal expert", XMF(I_cur, I_tmp, reg=True, experts="A", seed=rs), Z[tr], Z[te])
            run("Early-fusion LightGBM (default)", lgbm(False, rs), Z[tr][:, I_cur], Z[te][:, I_cur])
            run("XGBoost", xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=rs), Z[tr][:, I_cur], Z[te][:, I_cur], save=True)
            run("XGBoost + temporal context", xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=rs), Z[tr][:, I_tmp], Z[te][:, I_tmp])
            run("RF", RandomForestClassifier(200, n_jobs=2, random_state=rs), Z[tr][:, I_cur], Z[te][:, I_cur], save=True)
            if not a.fast:
                run("DT", DecisionTreeClassifier(random_state=rs), Z[tr][:, I_cur], Z[te][:, I_cur])
            # first-window analysis: rows with no history (pos==0) vs rest, for XMF fixed and XGBoost
            fw = pos[te] == 0
            for nm in ["XMF (fixed config)", "XGBoost"]:
                pr = P[nm].argmax(1)
                R[nm]["acc_first_window"] = float((pr[fw] == yte[fw]).mean()) if fw.any() else None
                R[nm]["acc_later_windows"] = float((pr[~fw] == yte[~fw]).mean())
                R[nm]["n_first_window"] = int(fw.sum())
            np.savez_compressed(os.path.join(a.out, f"probs_{a.tag}", f"{key}.npz"), idx=te, y=yte, **{n.replace(" ", "_"): p for n, p in P.items()})
            res["folds"][key] = R
            json.dump(res, open(out_path, "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True); p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results2"))
    p.add_argument("--tag", default="10s"); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--nested", type=int, default=1); p.add_argument("--gap_s", type=float, default=15)
    p.add_argument("--purge", type=int, default=2); p.add_argument("--attack_only", type=int, default=0)
    p.add_argument("--fast", type=int, default=0)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); main(a)
