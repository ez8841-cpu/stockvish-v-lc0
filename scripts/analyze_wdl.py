
import sys
import numpy as np
import pandas as pd
from scipy import stats

INPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else \
    "../data/full_s1_sf1.0s_lc0n800.csv"

df = pd.read_csv(INPUT_FILE)

# Original scoring logic, adapted to the actual CSV.
# Average the WDL probability for the correct tablebase
# result over the available top 3 engine moves.

def true_prob(row, engine, k):
    w = float(row[f"{engine}_w{k}"])
    d = float(row[f"{engine}_d{k}"])
    l = float(row[f"{engine}_l{k}"])

    total = w + d + l
    if total <= 0:
        raise ValueError("WDL probabilities sum to zero")

    true_class = str(row["tb_class"]).strip().lower()

    part = {
        "win": w,
        "draw": d,
        "loss": l
    }[true_class]

    return part / total


def position_score(row, engine):
    vals = []

    for k in range(1, 4):
        move = row[f"{engine}_move{k}"]

        if pd.isna(move) or str(move).strip() == "":
            continue

        vals.append(true_prob(row, engine, k))

    if not vals:
        return np.nan

    return np.mean(vals)


# Calculate one score per position for each engine.

df["sf_score"] = df.apply(
    lambda r: position_score(r, "sf"), axis=1
)

df["lc0_score"] = df.apply(
    lambda r: position_score(r, "lc0"), axis=1
)

df = df.dropna(subset=["sf_score", "lc0_score"])

df["difference"] = df["sf_score"] - df["lc0_score"]

# SANITY CHECK

print("\nSANITY CHECK: OVERALL SCORES")
print(f"Stockfish: {df['sf_score'].mean():.4f}")
print(f"Leela:     {df['lc0_score'].mean():.4f}")

print("\nScores by tablebase class:")
print(
    df.groupby("tb_class")[["sf_score", "lc0_score"]]
    .mean()
)

# Statistical comparisons.
# Treat each configuration as one observation, using the
# mean paired difference across positions in that configuration.

categories = {
    "Overall": df,
    "Win": df[df["tb_class"].str.lower() == "win"],
    "Draw": df[df["tb_class"].str.lower() == "draw"],
    "Loss": df[df["tb_class"].str.lower() == "loss"]
}

results = []

for name, subset in categories.items():

    grouped = subset.groupby("config")

    config_sf = grouped["sf_score"].mean()
    config_lc0 = grouped["lc0_score"].mean()

    differences = (config_sf - config_lc0).dropna()

    n = len(differences)
    mean_diff = differences.mean()
    sd = differences.std(ddof=1)
    se = sd / np.sqrt(n)

    t_stat, p_value = stats.ttest_1samp(
        differences, popmean=0
    )

    critical = stats.t.ppf(0.975, n - 1)

    ci_low = mean_diff - critical * se
    ci_high = mean_diff + critical * se

    results.append({
        "Category": name,
        "Positions": len(subset),
        "Configs": n,
        "Stockfish": config_sf.mean(),
        "Leela": config_lc0.mean(),
        "Difference": mean_diff,
        "95% CI Low": ci_low,
        "95% CI High": ci_high,
        "t-statistic": t_stat,
        "p-value": p_value
    })

# Holm-Bonferroni correction for the four tests.

p_values = [r["p-value"] for r in results]
order = np.argsort(p_values)

adjusted = np.empty(len(p_values))
running_max = 0

for rank, idx in enumerate(order):
    adjusted_p = (len(p_values) - rank) * p_values[idx]
    running_max = max(running_max, adjusted_p)
    adjusted[idx] = min(running_max, 1.0)

for i, result in enumerate(results):
    result["Holm p-value"] = adjusted[i]
    result["Significant"] = adjusted[i] < 0.05

results_df = pd.DataFrame(results)

print("\n" + "=" * 110)
print("WDL ACCURACY: STATISTICAL COMPARISON")
print("=" * 110)

print(results_df.to_string(index=False))

results_df.to_csv("wdl_statistical_results.csv", index=False)

print("\nSaved results to wdl_statistical_results.csv")

