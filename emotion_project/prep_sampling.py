"""上采样/下采样数据增强:
- 上采样: 对稀疏类(grief/pride/relief/nervousness/embarrassment)复制正例到 ~500
- 下采样: neutral 砍到 5000
生成新 train CSV,训练时用新文件。
"""
import csv, random, os

LABELS = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

BASE = '/data2/yangzhichuan_workdir/small_workdir/emotion_project/data'

def load_csv(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        r = csv.DictReader(f)
        header = r.fieldnames
        for row in r:
            rows.append(row)
    return header, rows

header, rows = load_csv(f'{BASE}/go_emotions_train.csv')

# 统计每类正例
from collections import defaultdict
pos_indices = defaultdict(list)
for idx, row in enumerate(rows):
    for c in LABELS:
        if row[c] == '1':
            pos_indices[c].append(idx)

# 上采样: 稀疏类正例补到 500
UP_TARGET = 500
UP_CLASSES = ['grief','pride','relief','nervousness','embarrassment']
random.seed(42)
new_rows = list(rows)
for c in UP_CLASSES:
    cur = len(pos_indices[c])
    need = UP_TARGET - cur
    if need <= 0:
        continue
    # 从该类的正例中采样补足
    pool = pos_indices[c]
    extra = [rows[i] for i in random.choices(pool, k=need)]
    new_rows.extend(extra)
    print(f'Upsample {c}: {cur} -> {cur+need} (+{need})')

# 下采样: neutral 正例砍到 5000
DN_TARGET = 5000
neutral_pos = pos_indices['neutral']
cur_n = len(neutral_pos)
if cur_n > DN_TARGET:
    keep = set(random.sample(neutral_pos, DN_TARGET))
    # 但 neutral=1 的样本可能同时有其他标签,不能直接删行
    # 更简单: 把 neutral 列置 0 对多余样本,或直接砍 neutral 标签
    # 折中: 下采样 neutral=1 的样本行数
    neutral_rows = [i for i in neutral_pos]
    drop_n = set(random.sample(neutral_rows, cur_n - DN_TARGET))
    new_rows = [r for i, r in enumerate(new_rows) if i not in drop_n]
    print(f'Downsample neutral: {cur_n} -> {DN_TARGET} (-{cur_n - DN_TARGET})')

print(f'Total rows: {len(rows)} -> {len(new_rows)}')

with open(f'{BASE}/go_emotions_train_sampled.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(new_rows)
print('saved to go_emotions_train_sampled.csv')
