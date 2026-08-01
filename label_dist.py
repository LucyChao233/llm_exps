import csv
from collections import Counter

base = "/data2/yangzhichuan_workdir/small_workdir/emotion_project/data"
splits = ["train", "val", "test"]

# header: text + label columns
rows = {}
for sp in splits:
    with open(f"{base}/go_emotions_{sp}.csv", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        labels = header[1:]
        cnt = Counter()
        total = 0
        for row in r:
            total += 1
            for i, v in enumerate(row[1:]):
                if v == "1":
                    cnt[labels[i]] += 1
        rows[sp] = (total, cnt, labels)

print(f"{'label':22} | {'train':>7} {'val':>6} {'test':>6} | {'total':>6}")
print("-" * 60)
all_labels = rows["train"][2]
for lab in all_labels:
    tr = rows["train"][1][lab]
    va = rows["val"][1][lab]
    te = rows["test"][1][lab]
    print(f"{lab:22} | {tr:>7} {va:>6} {te:>6} | {tr+va+te:>6}")

print("-" * 60)
for sp in splits:
    total, cnt, labels = rows[sp]
    npos = sum(cnt.values())
    print(f"{sp}: {total} 样本, {npos} 正例标签, 平均标签数/样本 = {npos/total:.3f}")
