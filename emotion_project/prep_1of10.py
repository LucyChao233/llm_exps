"""均匀降采样到 1/10: 从 train 随机取 10% 样本,保持原分布。"""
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

N = len(rows)
sample_n = N // 10
sampled = random.sample(rows, sample_n)

# 统计分布对比
from collections import Counter
orig_cnt = Counter()
samp_cnt = Counter()
for r in rows:
    for c in LABELS:
        if r[c] == '1':
            orig_cnt[c] += 1
for r in sampled:
    for c in LABELS:
        if r[c] == '1':
            samp_cnt[c] += 1

print(f'Original: {N}, 1/10: {sample_n}')
print(f'{"label":18} {"orig":>6} {"1/10":>6} {"ratio":>6}')
for c in LABELS:
    print(f'{c:18} {orig_cnt[c]:>6} {samp_cnt[c]:>6} {samp_cnt[c]/max(orig_cnt[c],1)*10:>5.1f}x')

with open(f'{BASE}/go_emotions_train_1of10.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(sampled)
print(f'\nsaved to go_emotions_train_1of10.csv')
