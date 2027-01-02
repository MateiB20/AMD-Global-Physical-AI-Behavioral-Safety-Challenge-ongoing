import pandas as pd
from pathlib import Path

old_path = Path("generated/generated/Train.csv")
new_path = Path("generated_b/generated/Train.csv")

old = pd.read_csv(old_path)
new = pd.read_csv(new_path)

print("Old episodes:", len(old))
print("New episodes:", len(new))

overlap = set(old["ID"]) & set(new["ID"])

print("Overlapping IDs:", len(overlap))

if overlap:
    raise ValueError("Duplicate episode IDs detected!")

old["sequence_path"] = old["sequence_path"].apply(
    lambda p: (Path("../..") / old_path.parent / p.replace('\\', "/")).as_posix()
)

new["sequence_path"] = new["sequence_path"].apply(
    lambda p: (Path("../..") / new_path.parent / p.replace('\\', "/")).as_posix()
)

combined = pd.concat([old, new], ignore_index=True)

assert combined["sequence_path"].apply(
    lambda p: (Path("data/processed") / p).is_file()
).all(), "Some input files are missing!"

combined.to_csv("data/processed/Train_combined.csv", index=False)

print("Combined episodes:", len(combined))
print("Unique IDs:", combined["ID"].is_unique)