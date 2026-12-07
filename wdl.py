import pandas as pd

df = pd.read_csv("scored.csv")

# --- the probability an engine put on the TRUE result, for one line ---
def true_prob(row, e, k):
    w = row[f"{e}_w{k}"]
    d = row[f"{e}_d{k}"]
    l = row[f"{e}_l{k}"]
    total = w + d + l
    part = {"win": w, "draw": d, "loss": l}[row["tb_class"]]
    return part / total

# --- average over the first m lines for one position ---
def position_score(row, e):
    m = int(row["m"])
    vals = [true_prob(row, e, k) for k in range(1, m + 1)]
    return sum(vals) / len(vals)

df["sf_score"] = df.apply(lambda r: position_score(r, "sf"), axis=1)
df["lc0_score"] = df.apply(lambda r: position_score(r, "lc0"), axis=1)

# --- sanity check: is the WDL from the right side's point of view? ---
def top_label(row, e):
    vals = {"win": row[f"{e}_w1"], "draw": row[f"{e}_d1"], "loss": row[f"{e}_l1"]}
    return max(vals, key=vals.get)

for e in ["sf", "lc0"]:
    agree = (df.apply(lambda r: top_label(r, e), axis=1) == df["tb_class"]).mean()
    print(e, "biggest WDL component matches true result:", round(agree, 4))
print("(these should be close to 1. If they are far lower, tell me.)")
print()

# --- loop over every config ---
rows = []
for config in sorted(df["config"].unique()):
    sub = df[df["config"] == config]
    rows.append({
        "config": config,
        "n": len(sub),
        "sf": round(sub["sf_score"].mean(), 4),
        "lc0": round(sub["lc0_score"].mean(), 4),
    })

result = pd.DataFrame(rows)
result["diff"] = (result["sf"] - result["lc0"]).round(4)
result = result.sort_values("diff")

print(result.to_string(index=False))
result.to_csv("config_scores.csv", index=False)
print()

# --- overall and by true result ---
print("Overall  Stockfish:", round(df["sf_score"].mean(), 4),
      " Leela:", round(df["lc0_score"].mean(), 4))
print()
print(df.groupby("tb_class")[["sf_score", "lc0_score"]].mean().round(4))

df.to_csv("scored_wdl.csv", index=False)
print()
print("Saved config_scores.csv and scored_wdl.csv")
