"""Resolve portable CSV paths, including the original combined training index."""
from pathlib import Path


def observation_path(root, value):
    root = Path(root)
    path = Path(str(value).replace('\\', "/"))
    if root.name == "processed" and root.parent.name == "data" and path.parts[:1] in (("generated",), ("generated_b",)):
        root = root.parent.parent
    return root / path
