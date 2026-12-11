"""Aggregate res_*.json -> markdown tables (mean ± std over folds)."""
import json, sys, numpy as np

COLS = [("acc", "Acc"), ("macro_f1", "Macro-F1"), ("weighted_f1", "W-F1"), ("mcc", "MCC"), ("fpr", "FPR"), ("fnr", "FNR")]


def agg(res):
    F = res["folds"]; names = [m for m in next(iter(F.values())) if not m.startswith("_")]
    A = {}
    for m in names:
        rows = [F[f][m] for f in F if m in F[f]]
        A[m] = {c: (np.mean([r[c] for r in rows]), np.std([r[c] for r in rows])) for c, _ in COLS}
        A[m]["pc"] = np.mean([r["per_class_f1"] for r in rows], 0)
        for c in ("size_kb", "latency_us", "train_s", "params", "n_features"):
            if c in rows[0]: A[m][c] = np.mean([r[c] for r in rows])
        A[m]["source"] = rows[0]["source"]; A[m]["cm"] = np.sum([r["cm"] for r in rows], 0)
    return A


def ms(v, sd=True): return f"{v[0]:.4f} ± {v[1]:.4f}" if sd else f"{v[0]:.4f}"


def table(A, keys, sd=True, extra=True):
    h = "| Method | Source | " + " | ".join(n for _, n in COLS) + (" | Size (KB) | Latency (µs/sample) |" if extra else " |")
    s = [h, "|" + "---|" * (len(COLS) + 2 + (2 if extra else 0))]
    for k in keys:
        r = A[k]; line = f"| {k} | {r['source']} | " + " | ".join(ms(r[c], sd) for c, _ in COLS)
        if extra: line += f" | {r.get('size_kb', 0):,.0f} | {r.get('latency_us', 0):.1f} |"
        else: line += " |"
        s.append(line)
    return "\n".join(s)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        res = json.load(open(p)); A = agg(res); sd = len(res["folds"]) > 1
        print(f"\n## {p}  ({res['meta']['protocol']}, folds={len(res['folds'])}, rows={res['meta']['rows']})\n")
        rw = [k for k in A if k.startswith("RW")]; pr = [k for k in A if "proposed" in k]; ab = [k for k in A if k.startswith("Ablation")]
        print(table(A, sorted(rw + pr, key=lambda k: -A[k]["macro_f1"][0]), sd))
        if ab: print("\n" + table(A, pr + ab, sd, extra=False))
        names = res["meta"]["classes"]
        best = max(rw, key=lambda k: A[k]["macro_f1"][0]) if rw else None
        ks = ([best] if best else []) + pr
        print("\n| Class | " + " | ".join(ks) + " |\n|" + "---|" * (len(ks) + 1))
        for i, n in enumerate(names): print(f"| {n} | " + " | ".join(f"{A[k]['pc'][i]:.3f}" for k in ks) + " |")
        sh = [res["folds"][f]["_shap"] for f in res["folds"] if "_shap" in res["folds"][f]]
        if sh:
            g = {k: np.mean([s["overall"][k] for s in sh]) for k in sh[0]["overall"]}
            print("\nSHAP share:", {k: round(v, 3) for k, v in sorted(g.items(), key=lambda x: -x[1])})
