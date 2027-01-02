from pathlib import Path
import numpy as np

files = list(Path("generated").rglob("*.npz"))

annotations = [
    p for p in files
    if "annotation" in str(p).lower()
]

print("Annotation files:", len(annotations))

if annotations:
    path = annotations[0]

    print("Example:", path)

    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            print(
                key,
                z[key].shape,
                z[key].dtype
            )