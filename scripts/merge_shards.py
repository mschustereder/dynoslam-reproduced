# shard 0 -> data_test.csv, shards 1..11 -> data_train.csv; episode id = shard*1000 + local id
import os
import pandas as pd

D = os.path.expanduser("~/dynoslam")
out = os.path.join(D, "dynoslam/data")
parts = []
for s in range(12):
    df = pd.read_csv(os.path.join(D, f"data_gen/shard_{s}.csv"))
    df["episode"] = df["episode"] + s * 1000
    parts.append(df)
test, train = parts[0], pd.concat(parts[1:], ignore_index=True)
test.to_csv(os.path.join(out, "data_test.csv"), index=False)
train.to_csv(os.path.join(out, "data_train.csv"), index=False)
for n, d in [("test", test), ("train", train)]:
    print(n, "episodes", d["episode"].nunique(), "rows", len(d))
