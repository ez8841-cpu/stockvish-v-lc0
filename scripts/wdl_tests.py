import numpy as np
import pandas as pd
from scipy import stats

# ---- settings (record these in your methods) ----
SEED = 2026
B_PERM_BIG = 50000    # sign-flips for class and overall tests
B_PERM_CFG = 20000    # sign-flips for each configuration
B_BOOT = 10000        # bootstrap resamples for confidence intervals

rng = np.random.default_rng(SEED)

df = pd.read_csv("results/scored_wdl.csv")
# d > 0 means Stockfish scored higher, d < 0 means Leela scored higher
df["d"] = df["sf_score"] - df["lc0_score"]


def perm_pvalue(d, B):
    """Paired sign-flip permutation test on the mean difference."""
    n = len(d)
    obs = abs(d.mean())
    chunk = max(50, 2_000_000 // n)
    count, done = 0, 0
    while done < B:
        k = min(chunk, B - done)
        signs = rng.integers(0, 2, size=(k, n)).astype(np.float64) * 2 - 1
        means = np.abs(signs @ d) / n
        count += int((means >= obs - 1e-12).sum())
        done += k
    return (count + 1) / (B + 1)


def boot_ci(d, strata, B):
    """95% bootstrap CI for the mean, resampling within each config."""
    n = len(d)
    sums = np.zeros(B)
    for s in np.unique(strata):
        ds = d[strata == s]
        idx = rng.integers(0, len(ds), size=(B, len(ds)))
        sums += ds[idx].sum(axis=1)
    means = sums / n
    return np.percentile(means, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for j, i in enumerate(order):
        rank = m - j
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


def run_test(sub, B_perm):
    d = sub["d"].to_numpy()
    sd = d.std(ddof=1)
    lo, hi = boot_ci(d, sub["config"].to_numpy(), B_BOOT)
    try:
        wil = stats.wilcoxon(d).pvalue
    except ValueError:  # all differences exactly zero
        wil = np.nan
    return {
        "n": len(d),
        "sf_mean": sub["sf_score"].mean(),
        "lc0_mean": sub["lc0_score"].mean(),
        "mean_diff": d.mean(),
        "ci_lo": lo,
        "ci_hi": hi,
        "d_z": d.mean() / sd if sd > 0 else np.nan,
        "perm_p": perm_pvalue(d, B_perm) if sd > 0 else 1.0,
        "wilcoxon_p": wil,
    }


# ---------- family 1: win / draw / loss, then the overall test ----------
rows = []
for cls in ["win", "draw", "loss"]:
    r = run_test(df[df["tb_class"] == cls], B_PERM_BIG)
    r["group"] = cls
    rows.append(r)
class_df = pd.DataFrame(rows)
class_df["perm_p_holm"] = holm(class_df["perm_p"])   # corrected over the 3 classes

overall = run_test(df, B_PERM_BIG)
overall["group"] = "overall"
overall["perm_p_holm"] = np.nan                       # single test, no correction
class_df = pd.concat([class_df, pd.DataFrame([overall])], ignore_index=True)
class_df = class_df[["group", "n", "sf_mean", "lc0_mean", "mean_diff",
                     "ci_lo", "ci_hi", "d_z", "perm_p", "perm_p_holm", "wilcoxon_p"]]

# ---------- family 2: the 110 configurations ----------
rows = []
for config in sorted(df["config"].unique()):
    r = run_test(df[df["config"] == config], B_PERM_CFG)
    r["config"] = config
    rows.append(r)
cfg_df = pd.DataFrame(rows)
cfg_df["perm_p_holm"] = holm(cfg_df["perm_p"])
cfg_df["perm_p_bh"] = benjamini_hochberg(cfg_df["perm_p"])
cfg_df = cfg_df[["config", "n", "sf_mean", "lc0_mean", "mean_diff",
                 "ci_lo", "ci_hi", "d_z", "perm_p", "perm_p_holm",
                 "perm_p_bh", "wilcoxon_p"]]
cfg_df = cfg_df.sort_values("perm_p").reset_index(drop=True)

# ---------- output ----------
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
fmt = lambda x: f"{x:.4g}"

print("Settings: seed", SEED, "| sign-flips (class/overall)", B_PERM_BIG,
      "| sign-flips (config)", B_PERM_CFG, "| bootstrap", B_BOOT)
print("Mean diff = Stockfish minus Leela (negative means Leela higher).")
print("Smallest possible permutation p-value:",
      f"{1/(B_PERM_BIG+1):.1e} (class/overall),", f"{1/(B_PERM_CFG+1):.1e} (config)")
print()
print("=== By true result, plus overall ===")
print(class_df.to_string(index=False, float_format=fmt))
print()
print("=== 110 configurations (sorted by p-value; top 25) ===")
print(cfg_df.head(25).to_string(index=False, float_format=fmt))
print()
print("Configs with raw p < 0.05:      ", int((cfg_df["perm_p"] < 0.05).sum()), "of 110")
print("Configs with Holm p < 0.05:     ", int((cfg_df["perm_p_holm"] < 0.05).sum()), "of 110")
print("Configs with BH p < 0.05:       ", int((cfg_df["perm_p_bh"] < 0.05).sum()), "of 110")
print("  of those (Holm): Stockfish higher in",
      int(((cfg_df["perm_p_holm"] < 0.05) & (cfg_df["mean_diff"] > 0)).sum()),
      "| Leela higher in",
      int(((cfg_df["perm_p_holm"] < 0.05) & (cfg_df["mean_diff"] < 0)).sum()))

class_df.to_csv("wdl_tests_class.csv", index=False)
cfg_df.to_csv("wdl_tests_config.csv", index=False)
print()
print("Saved wdl_tests_class.csv and wdl_tests_config.csv")
