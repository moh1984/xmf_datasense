"""DataSense loading, cleaning, modality split and evaluation splits."""
import glob, os, tarfile
import numpy as np
import pandas as pd

META = ["device_name", "device_mac", "label_full", "label1", "label2", "label3", "label4",
        "timestamp", "timestamp_start", "timestamp_end"]
# list-valued / identity columns: dropped to avoid identity leakage (attacker IP/MAC/port strings)
STRING_SUFFIX = ["_ips_all", "_ips_dst", "_ips_src", "_macs_all", "_macs_dst", "_macs_src",
                 "_ports_all", "_ports_dst", "_ports_src", "_protocols_all", "_protocols_dst",
                 "_protocols_src", "log_data-types"]


def extract_archives(src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(src_dir, "*.tar.xz")) + glob.glob(os.path.join(src_dir, "*.tar")):
        with tarfile.open(f) as t:
            members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".csv")
                       and ".." not in m.name and not m.name.startswith("/")]
            for m in members:
                m.name = os.path.basename(m.name)
                if not os.path.exists(os.path.join(out_dir, m.name)):
                    t.extract(m, out_dir)
    for f in glob.glob(os.path.join(src_dir, "*.csv")):
        dst = os.path.join(out_dir, os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(f), dst)
    return sorted(glob.glob(os.path.join(out_dir, "*.csv")))


def load(csv_files):
    dfs = [pd.read_csv(f, low_memory=False) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    return df


def modality_columns(df):
    drop = set(META)
    net, sen = [], []
    for c in df.columns:
        if c in drop or any(c.endswith(s) or c == s for s in STRING_SUFFIX):
            continue
        if c.startswith("network_"):
            net.append(c)
        elif c.startswith("log_"):
            sen.append(c)
    return net, sen


def clean(df, net, sen):
    for c in net + sen:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[net + sen] = df[net + sen].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    # drop constant columns
    keep_n = [c for c in net if df[c].nunique() > 1]
    keep_s = [c for c in sen if df[c].nunique() > 1]
    return df, keep_n, keep_s


def make_labels(df, task, cat_col, fine_col):
    if task == "binary":
        y = (df[cat_col].astype(str).str.lower() != "benign").astype(int).values
        names = ["Benign", "Attack"]
    elif task == "category":
        names = sorted(df[cat_col].astype(str).unique())
        y = df[cat_col].astype(str).map({n: i for i, n in enumerate(names)}).values
    else:
        names = sorted(df[fine_col].astype(str).unique())
        y = df[fine_col].astype(str).map({n: i for i, n in enumerate(names)}).values
    return y, names


def split_random(y, seed=42, groups=None):
    """Stratified ~70/10/20. With `groups` (time-window id) all devices of one window stay in
    the same partition, so concurrent rows of a test window are never seen in training."""
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    idx = np.arange(len(y))
    if groups is None:
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.125, stratify=y[tr], random_state=seed)
        return tr, va, te
    sg = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    tr, te = next(sg.split(idx, y, groups))
    sg2 = StratifiedGroupKFold(8, shuffle=True, random_state=seed)
    a, b = next(sg2.split(tr, y[tr], groups[tr]))
    return tr[a], tr[b], te


def split_temporal(df, group_col, time_col="timestamp_start"):
    """Leakage-aware: inside every capture (group), first 70% of windows -> train,
    next 10% -> val, last 20% -> test. Adjacent windows never straddle train/test randomly."""
    t = pd.to_numeric(df[time_col], errors="coerce")
    if t.isna().all():
        t = pd.to_datetime(df[time_col], errors="coerce").astype("int64")
    tr, va, te = [], [], []
    for _, g in df.assign(_t=t.values).groupby(group_col):
        times = np.sort(g["_t"].unique())
        if len(times) < 5:
            tr.extend(g.index); continue
        c1, c2 = times[int(len(times) * 0.7)], times[int(len(times) * 0.8)]
        tr.extend(g.index[g["_t"] < c1]); va.extend(g.index[(g["_t"] >= c1) & (g["_t"] < c2)])
        te.extend(g.index[g["_t"] >= c2])
    return np.array(tr), np.array(va), np.array(te)
