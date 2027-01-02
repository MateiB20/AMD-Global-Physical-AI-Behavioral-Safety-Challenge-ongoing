from pathlib import Path
import numpy as np
import pandas as pd

train_csv = Path("generated/generated/Train.csv")
table = pd.read_csv(train_csv)

path = train_csv.parent / table.iloc[0]["sequence_path"]

with np.load(path, allow_pickle=False) as z:
    for key in z.files:
        print(f"\n{key}")
        print("Shape:", z[key].shape)
        print("Type:", z[key].dtype)

        if z[key].size <= 200:
            print(z[key])