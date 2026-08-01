import os, csv
from datasets import load_dataset

os.makedirs("data", exist_ok=True)
ds = load_dataset("google-research-datasets/go_emotions")
label_names = ds["train"].features["labels"].feature.names
n = len(label_names)
print("标签数:", n, label_names)

def to_row(ex):
    vec = [0]*n
    for lid in ex["labels"]:
        vec[lid] = 1
    return [ex["text"]] + vec

splits = {"train": ds["train"], "val": ds["validation"], "test": ds["test"]}
header = ["text"] + label_names
for name, split in splits.items():
    path = f"data/go_emotions_{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for ex in split:
            w.writerow(to_row(ex))
    print(f"写 {path}: {len(split)} 行")
