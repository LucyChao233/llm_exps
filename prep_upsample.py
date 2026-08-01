"""纯上采样: 稀疏类正例补到 500,不动其他类(含 neutral 保持 14219)。"""
import csv, random, os

LABELS = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

BASE = '/data2/yangzhichuan_workdir/small_workdir/emotion_project/data'
random.seed(42)

header, rows = [], []
with open(f'{BASE}/go_emotions_train.csv', encoding='utf-8') as f:
    r = csv.DictReader(f)
    header = r.fieldnames
    for row in r:
        rows.append(row)

# 每类正例索引
from collections import defaultdict
pos_indices = defaultdict(list)
for idx, row in enumerate(rows):
    for c in LABELS:
        if row[c] == '1':
            pos_indices[c].append(idx)

UP_TARGET = 500
UP_CLASSES = ['grief','pride','relief','nervousness','embarrassment']
new_rows = list(rows)
for c in UP_CLASSES:
    cur = len(pos_indices[c])
    need = UP_TARGET - cur
    if need <= 0:
        print(f'{c}: {cur} already >= {UP_TARGET}, skip')
        continue
    pool = pos_indices[c]
    extra = [rows[i] for i in random.choices(pool, k=need)]
    new_rows.extend(extra)
    print(f'Upsample {c}: {cur} -> {cur+need} (+{need})')

print(f'Total: {len(rows)} -> {len(new_rows)}')

with open(f'{BASE}/go_emotions_train_upsample.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(new_rows)
print('saved to go_emotions_train_upsample.csv')
