import pandas as pd

df = pd.read_csv("scored_wdl.csv")

# the engine's predicted result = the biggest of W, D, L on line 1
def predicted(row, e):
    vals = {"win": row[f"{e}_w1"], "draw": row[f"{e}_d1"], "loss": row[f"{e}_l1"]}
    return max(vals, key=vals.get)

for e in ["sf", "lc0"]:
    df[f"{e}_pred"] = df.apply(lambda r: predicted(r, e), axis=1)
    df[f"{e}_eval_ok"] = df[f"{e}_pred"] == df["tb_class"]

print("Evaluation accuracy overall")
print("  Stockfish:", round(df["sf_eval_ok"].mean(), 4))
print("  Leela:    ", round(df["lc0_eval_ok"].mean(), 4))
print()

# confusion matrices: rows = true result, columns = what the engine said
for e in ["sf", "lc0"]:
    print(e, "confusion matrix (rows = truth, columns = engine's prediction)")
    print(pd.crosstab(df["tb_class"], df[f"{e}_pred"]))
    print()

# accuracy by true result
print("Accuracy by true result")
print(df.groupby("tb_class")[["sf_eval_ok", "lc0_eval_ok"]].mean().round(4))
print()

# loop over configs
rows = []
for config in sorted(df["config"].unique()):
    sub = df[df["config"] == config]
    rows.append({
        "config": config,
        "sf_acc": round(sub["sf_eval_ok"].mean(), 4),
        "lc0_acc": round(sub["lc0_eval_ok"].mean(), 4),
    })

result = pd.DataFrame(rows)
result["diff"] = (result["sf_acc"] - result["lc0_acc"]).round(4)
result = result.sort_values("diff")

print("Configs where the engines differ most (top and bottom 10)")
print(result.head(10).to_string(index=False))
print("...")
print(result.tail(10).to_string(index=False))

result.to_csv("config_eval_acc.csv", index=False)
df.to_csv("scored_eval.csv", index=False)
print()
print("Saved config_eval_acc.csv and scored_eval.csv")
