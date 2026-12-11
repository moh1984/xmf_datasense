"""Causal temporal context and SHAP feature grouping used by XMF (Section 4 of the paper)."""
import numpy as np
import pandas as pd


def temporal_context(df, cols, k=3, stream=("label_full", "device_name"), time_col="timestamp_start"):
    """Causal per-device-stream context: rolling mean/std over the last k windows (incl. current)
    and the change from the previous window. Uses only past/current windows of the same device."""
    t = pd.to_datetime(df[time_col])
    d = df.assign(_t=t).sort_values(list(stream) + ["_t"])
    g = d.groupby(list(stream), sort=False)[cols]
    rm = g.rolling(k, min_periods=1).mean().reset_index(level=list(range(len(stream))), drop=True)
    rs = g.rolling(k, min_periods=1).std().reset_index(level=list(range(len(stream))), drop=True).fillna(0)
    dl = (d[cols] - g.shift(1)).fillna(0)
    T = pd.concat([rm.add_prefix("tmean_"), rs.add_prefix("tstd_"), dl.add_prefix("tdel_")], axis=1)
    return T.loc[df.index].astype(np.float32)


def group_of2(col):
    base = col.split("_", 1)[1] if col.startswith(("tmean_", "tstd_", "tdel_")) else col
    temporal = col.startswith(("tmean_", "tstd_", "tdel_"))
    mod = "Network" if base.startswith("network_") else "Sensor" if base.startswith("log_") else "Other"
    return f"{mod} ({'temporal' if temporal else 'current window'})"
