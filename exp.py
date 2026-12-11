"""Final experiment runner: related-work re-implementations vs proposed XMF on DataSense.

Protocols
  capture : 5-fold StratifiedGroupKFold, groups = attack capture session (label_full) or 5-min benign
            block -> test captures are never seen in training (primary, leakage-aware)
  row     : single stratified 70/10/20 row split (protocol used in the related works; optimistic
            because 10-s windows overlap by 5 s)
"""
import argparse, json, os, sys, time, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb, lightgbm as lgb, torch
import data as D, features as FE, nets as N

SEED = 42


def slog(x): return np.sign(x) * np.log1p(np.abs(x))


def metrics(y, P, names):
    """FPR/FNR are benign-versus-attack rates; they are None when there is no benign class (attack-only task)."""
    yp = P.argmax(1)
    if "benign" in list(names):
        bi = list(names).index("benign"); b = y == bi
        fpr, fnr = float((yp[b] != bi).mean()), float((yp[~b] == bi).mean())
    else:
        fpr = fnr = None
    return dict(acc=accuracy_score(y, yp), macro_p=precision_score(y, yp, average="macro", zero_division=0),
                macro_r=recall_score(y, yp, average="macro", zero_division=0),
                macro_f1=f1_score(y, yp, average="macro", zero_division=0),
                weighted_f1=f1_score(y, yp, average="weighted", zero_division=0), mcc=matthews_corrcoef(y, yp),
                fpr=fpr, fnr=fnr,
                per_class_f1=f1_score(y, yp, average=None, labels=range(len(names)), zero_division=0).tolist(),
                cm=confusion_matrix(y, yp, labels=range(len(names))).tolist())


def size_kb(o):
    if isinstance(o, torch.nn.Module): return N.n_params(o) * 4 / 1024
    if hasattr(o, "booster_"): return len(o.booster_.model_to_string()) / 1024
    if isinstance(o, xgb.XGBClassifier): return len(o.get_booster().save_raw("ubj")) / 1024
    return len(pickle.dumps(o)) / 1024


def lat_us(fn, n):
    best = 1e9
    for _ in range(3):
        t = time.perf_counter(); fn(n); best = min(best, time.perf_counter() - t)
    return best / n * 1e6


def lg(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, class_weight="balanced", colsample_bytree=0.7, verbose=-1, n_jobs=2, random_state=SEED)
    p.update(kw); return lgb.LGBMClassifier(**p)


REG = dict(num_leaves=15, min_child_samples=40, colsample_bytree=0.5, reg_lambda=5)


def main(a):
    files = sorted(a.files)
    dfs = []
    for f in files:
        cols = pd.read_csv(f, nrows=0).columns
        use = [c for c in cols if c in D.META or not any(c.endswith(s) or c == s for s in D.STRING_SUFFIX)]
        dfs.append(pd.read_csv(f, usecols=use, low_memory=False))
    df = pd.concat(dfs, ignore_index=True)
    net, sen = D.modality_columns(df); df, net, sen = D.clean(df, net, sen)
    y, names = D.make_labels(df, "category", "label2", "label3")
    names = ["benign"] + [n for n in names if n != "benign"]
    y = df["label2"].astype(str).map({n: i for i, n in enumerate(names)}).values
    ybin = (y != 0).astype(int)
    ts = pd.to_datetime(df.timestamp_start)
    grp = np.where(df.label2 == "benign", "benign_" + ((ts - ts.min()).dt.total_seconds() // 300).astype(int).astype(str), df.label_full)
    T = FE.temporal_context(df, net + sen)
    Tn = [c for c in T if c.split("_", 1)[1] in net]; Ts = [c for c in T if c.split("_", 1)[1] in sen]
    print(f"rows={len(df)} net={len(net)} sen={len(sen)} temporal={T.shape[1]} classes={names}", flush=True)

    raw = df[net + sen].values.astype(np.float32); Tv = T.values
    nN, k = len(net), len(names)
    if a.protocol == "capture":
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, y, grp))
    else:
        idx = np.arange(len(y)); tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED); folds = [(tr, te)]
    out = {"meta": dict(protocol=a.protocol, files=[os.path.basename(f) for f in files], rows=len(df), classes=names,
                        n_net=len(net), n_sen=len(sen), n_temporal=T.shape[1]), "folds": {}}
    path = os.path.join(a.out, f"res_{a.tag}_{a.protocol}.json")
    want = lambda name: (not a.only) or any(o in name for o in a.only)

    for fi, (trv, te) in enumerate(folds):
        if a.fold_ids and fi not in a.fold_ids: continue
        # validation (for early stopping of neural nets) taken group-wise from the training part
        if a.protocol == "capture":
            ia, ib = next(StratifiedGroupKFold(8, shuffle=True, random_state=SEED).split(trv, y[trv], grp[trv])); tr, va = trv[ia], trv[ib]
        else:
            tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=SEED)
        print(f"\n=== fold {fi} train={len(tr)} val={len(va)} test={len(te)} test classes={np.bincount(y[te], minlength=k).tolist()}", flush=True)
        R = out["folds"].setdefault(str(fi), {})
        sc = StandardScaler().fit(slog(raw[trv])); X = np.clip(sc.transform(slog(raw)), -10, 10).astype(np.float32)
        Xtr, Xva, Xte, Xtrv = X[tr], X[va], X[te], X[trv]
        ytr, yva, yte, ytrv = y[tr], y[va], y[te], y[trv]
        d = X.shape[1]
        nlat = min(2000, len(te))

        def rec(name, src, model, P, tt, lat, **extra):
            m = metrics(yte, P, names); m.update(source=src, train_s=round(tt, 1), latency_us=round(lat, 2), size_kb=round(size_kb(model), 1), **extra)
            if isinstance(model, torch.nn.Module): m["params"] = N.n_params(model)
            R[name] = m; json.dump(out, open(path, "w"))
            print(f"{name:44s} acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} MCC={m['mcc']:.4f} FPR={m['fpr']} FNR={m['fnr']} "
                  f"t={tt:.0f}s {lat:.1f}us {m['size_kb']:.0f}KB", flush=True)

        def sk(name, src, model, A=None):
            if not want(name): return
            A = (Xtrv, Xte) if A is None else A
            t = time.time(); model.fit(A[0], ytrv); tt = time.time() - t
            rec(name, src, model, model.predict_proba(A[1]), tt, lat_us(lambda n: model.predict_proba(A[1][:n]), nlat))

        def tor(name, src, model, Atr, Ava, Ate, **kw):
            if not want(name): return
            torch.manual_seed(SEED); t = time.time()
            kw.setdefault('patience', a.patience); model = N.fit_torch(model, Atr, ytr, Ava, yva, k, epochs=a.epochs, max_minutes=a.max_min, **kw); tt = time.time() - t
            rec(name, src, model, N.predict_torch(model, Ate), tt, lat_us(lambda n: N.predict_torch(model, [x[:n] for x in Ate]), nlat))

        RW1 = "Firouzi et al. 2025 (DataSense paper)"
        sk("RW1-DT", RW1, DecisionTreeClassifier(random_state=SEED))
        sk("RW1-RF", RW1, RandomForestClassifier(200, n_jobs=2, random_state=SEED))
        sk("RW1-KNN", RW1, KNeighborsClassifier(5, n_jobs=2))
        sk("RW1-XGBoost", RW1, xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=SEED))
        sk("RW1-HybridML (RF+SVM+KNN -> LR)", RW1, StackingClassifier(
            [("rf", RandomForestClassifier(100, n_jobs=2, random_state=SEED)), ("svm", CalibratedClassifierCV(LinearSVC(max_iter=3000), cv=3)),
             ("knn", KNeighborsClassifier(5, n_jobs=2))], final_estimator=LogisticRegression(max_iter=1000), cv=3))
        tor("RW1-CNN", RW1, N.CNN1D(d, k), [Xtr], [Xva], [Xte])
        tor("RW1-LSTM", RW1, N.LSTMNet(d, k), [Xtr], [Xva], [Xte])
        tor("RW1-CNN-LSTM", RW1, N.CNNLSTM(d, k), [Xtr], [Xva], [Xte])

        if want("RW2"):  # Explainable TabNet 2026
            import shap
            from imblearn.over_sampling import SMOTE
            from pytorch_tabnet.tab_model import TabNetClassifier
            t0 = time.time()
            sur = xgb.XGBClassifier(n_estimators=150, max_depth=6, tree_method="hist", n_jobs=2, random_state=SEED).fit(Xtr, ytr)
            sub = np.random.RandomState(SEED).choice(len(Xtr), min(3000, len(Xtr)), replace=False)
            sv = np.abs(np.asarray(shap.TreeExplainer(sur).shap_values(Xtr[sub])))
            ax = [i for i, s in enumerate(sv.shape) if s == d][0]
            imp = sv.mean(axis=tuple(i for i in range(sv.ndim) if i != ax))
            top = np.argsort(-imp)[:40]
            cnt = np.bincount(ytr, minlength=k); strat = {c: 500 for c in range(k) if 6 <= cnt[c] < 500}
            Xs_, ys_ = SMOTE(sampling_strategy=strat, random_state=SEED).fit_resample(Xtr[:, top], ytr) if strat else (Xtr[:, top], ytr)
            tn = TabNetClassifier(n_d=96, n_a=96, n_steps=7, gamma=1.5, lambda_sparse=1e-4, seed=SEED, verbose=0,
                                  optimizer_params=dict(lr=5e-3), scheduler_fn=torch.optim.lr_scheduler.StepLR, scheduler_params=dict(step_size=15, gamma=0.5))
            tn.fit(Xs_, ys_, eval_set=[(Xva[:, top], yva)], eval_metric=["accuracy"], max_epochs=a.tab_epochs, patience=a.tab_patience,
                   batch_size=1024, virtual_batch_size=128)
            rec("RW2-TabNet (SHAP top-40 + SMOTE)", "Explainable TabNet (JESA 2026)", tn.network, tn.predict_proba(Xte[:, top]), time.time() - t0,
                lat_us(lambda n: tn.predict_proba(Xte[:n, top]), nlat))

        if want("RW3"):  # CKAN-AFG 2026
            rfs = RandomForestClassifier(100, n_jobs=2, random_state=SEED).fit(Xtr, ytr); t55 = np.argsort(-rfs.feature_importances_)[:min(55, d)]
            tor("RW3-CKAN-AFG", "CKAN-AFG (Frontiers 2026)", N.CKANAFG(len(t55), k), [Xtr[:, t55]], [Xva[:, t55]], [Xte[:, t55]])

        if want("RW4"):  # DeepSense-style 2026
            t0 = time.time(); bm = ytrv == 0; mu, sd = Xtrv[bm].mean(0), Xtrv[bm].std(0) + 1e-6
            rs = lambda Z: (np.abs((Z - mu) / sd) > 4).mean(1, keepdims=True).astype(np.float32)
            A_tr, A_va, A_te = [np.hstack([Z, rs(Z)]) for Z in (Xtr, Xva, Xte)]
            base = [RandomForestClassifier(150, n_jobs=2, random_state=SEED), xgb.XGBClassifier(n_estimators=200, max_depth=8, tree_method="hist", n_jobs=2, random_state=SEED),
                    KNeighborsClassifier(5, n_jobs=2), LogisticRegression(max_iter=500)]
            w = []
            for b in base: b.fit(A_tr, ytr); w.append(f1_score(yva, b.predict(A_va), average="macro"))
            w = np.array(w) / sum(w); ens = lambda Z: sum(wi * b.predict_proba(Z) for wi, b in zip(w, base))
            rec("RW4-DeepSense-style (rules + weighted ensemble)", "DeepSense (Sensors 2026), approx.", base, ens(A_te), time.time() - t0, lat_us(lambda n: ens(A_te[:n]), nlat))

        tor("RW5-Late fusion (decision level)", "Decision-level fusion (Khandan et al. 2025)", N.LateFusion([nN, d - nN], k),
            [Xtr[:, :nN], Xtr[:, nN:]], [Xva[:, :nN], Xva[:, nN:]], [Xte[:, :nN], Xte[:, nN:]])
        tor("RW6-Cross-attention fusion", "Pinto et al. 2026 (supervised adaptation)", N.CrossAttnFusion(nN, d - nN, k),
            [Xtr[:, :nN], Xtr[:, nN:]], [Xva[:, :nN], Xva[:, nN:]], [Xte[:, :nN], Xte[:, nN:]], bs=256)

        # ---------------- proposed XMF ----------------
        Zall = np.hstack([raw, Tv]); fn_all = net + sen + list(T.columns)
        col = {c: i for i, c in enumerate(fn_all)}
        def sel(cols): return [col[c] for c in cols]
        I_cur, I_tmp = sel(net + sen), sel(net + sen + list(T.columns))

        def xmf(name, cur, tmp, reg=True, src="Proposed", keep=False):
            if not want(name): return
            kw = REG if reg else {}
            t = time.time(); ms = []
            for I in [i for i in (cur, tmp) if i]:
                ms.append((I, lg(**kw).fit(Zall[trv][:, I], ytrv)))
            tt = time.time() - t
            pred = lambda Z: np.mean([m.predict_proba(Z[:, I]) for I, m in ms], 0)
            Zte = Zall[te]
            rec(name, src, [m for _, m in ms], pred(Zte), tt, lat_us(lambda n: pred(Zte[:n]), nlat),
                n_features=len(set(sum([list(I) for I, _ in ms], []))))
            R[name]["size_kb"] = round(sum(size_kb(m) for _, m in ms), 1)
            if keep: return ms

        ms = xmf("XMF (proposed)", I_cur, I_tmp, keep=True)
        if True:  # each ablation is gated individually by want(name)
            xmf("Ablation: early fusion N+S, default GBM", I_cur, None, reg=False, src="Ablation")
            xmf("Ablation: network only", sel(net), sel(net + Tn), src="Ablation")
            xmf("Ablation: sensor only", sel(sen), sel(sen + Ts), src="Ablation")
            xmf("Ablation: w/o temporal expert", I_cur, None, src="Ablation")
            xmf("Ablation: w/o current-window expert", None, I_tmp, src="Ablation")
            xmf("Ablation: w/o regularisation", I_cur, I_tmp, reg=False, src="Ablation")
            nrng = [c for c in net + sen if not c.startswith("log_data-ranges")]
            xmf("Ablation: w/o sensor value ranges (date-confound check)", sel(nrng), sel(nrng + [c for c in T if c.split('_', 1)[1] in nrng]), src="Ablation")
        if ms and a.shap:
            import shap
            sub = np.random.RandomState(SEED).choice(te, min(1500, len(te)), replace=False)
            G = {}; PC = {}
            for I, m in ms:
                v = np.asarray(shap.TreeExplainer(m).shap_values(Zall[sub][:, I]))
                if v.shape[-1] == k and v.shape[0] == len(sub): v = v.transpose(2, 0, 1)
                imp = np.abs(v).mean(1)  # class x feat
                for j, c in enumerate([fn_all[i] for i in I]):
                    g = FE.group_of2(c); G[g] = G.get(g, 0) + imp[:, j].sum(); PC.setdefault(g, np.zeros(k)); PC[g] += imp[:, j]
                    PC.setdefault("__feat__" + c, np.zeros(k)); PC["__feat__" + c] += imp[:, j]
            tot = sum(G.values()); ctot = sum(v for g, v in PC.items() if not g.startswith("__"))
            feats = sorted([(g[len("__feat__"):], float(v.sum())) for g, v in PC.items() if g.startswith("__")], key=lambda x: -x[1])[:20]
            R["_shap"] = dict(overall={g: float(v / tot) for g, v in G.items()},
                              per_class={names[c]: {g: float(PC[g][c] / ctot[c]) for g in G} for c in range(k)}, top_features=feats)
            json.dump(out, open(path, "w")); print("SHAP:", {g: round(v / tot, 3) for g, v in G.items()}, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True); p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    p.add_argument("--tag", default="10s"); p.add_argument("--protocol", default="capture", choices=["capture", "row"])
    p.add_argument("--epochs", type=int, default=25); p.add_argument("--tab_epochs", type=int, default=30); p.add_argument("--max_min", type=float, default=4)
    p.add_argument("--only", nargs="*"); p.add_argument("--fold_ids", nargs="*", type=int); p.add_argument("--patience", type=int, default=5); p.add_argument("--tab_patience", type=int, default=8); p.add_argument("--shap", type=int, default=1)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); main(a)
