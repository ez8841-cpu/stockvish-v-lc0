import pandas as pd

df = pd.read_csv("results/full_s1_sf1.0s_lc0n800 copy200.csv")

# ---- sanity checks on the data itself ----
print("Rows:", len(df))
print("Configs:", df["config"].nunique())
per_config = df.groupby("config").size()
print("Rows per config: min", per_config.min(), "max", per_config.max())
print("Duplicate positions (same fen + config):", df.duplicated(subset=["config", "fen"]).sum())
print()

# ---- scoring ----
def to_bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])

for e in ["sf", "lc0"]:
    for i in [1, 2, 3]:
        df[f"{e}_is_optimal{i}"] = to_bool(df[f"{e}_is_optimal{i}"])

df["m"] = df["tb_n_optimal"].clip(upper=3)

def is_ok(row, e):
    for i in range(1, int(row["m"]) + 1):
        if not row[f"{e}_is_optimal{i}"]:
            return False
    return True

df["sf_ok"] = df.apply(lambda r: is_ok(r, "sf"), axis=1)
df["lc0_ok"] = df.apply(lambda r: is_ok(r, "lc0"), axis=1)

def categorize(row):
    if row["sf_ok"] and row["lc0_ok"]:
        return "both_ok"
    if row["lc0_ok"]:
        return "sf_only_wrong"
    if row["sf_ok"]:
        return "lc0_only_wrong"
    return "both_wrong"

df["category"] = df.apply(categorize, axis=1)

print("Rows where m is 0 (odd, worth a look):", (df["m"] == 0).sum())
print("Stockfish accuracy:", round(df["sf_ok"].mean(), 4))
print("Leela accuracy:    ", round(df["lc0_ok"].mean(), 4))
print()
print(df["category"].value_counts())
print()

for e in ["sf", "lc0"]:
    short = 0
    for i in [1, 2, 3]:
        short += ((df["m"] >= i) & df[f"{e}_move{i}"].isna()).sum()
    print(e, "missing lines that were needed:", short)

df.to_csv("scored.csv", index=False)
print("Saved scored.csv")
