"""纯下采样: neutral 正例从 14219 砍到 5000,不动其他类。"""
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

# 找所有 neutral=1 的行索引
neutral_pos = [i for i, r in enumerate(rows) if r['neutral'] == '1']
DN_TARGET = 5000
cur_n = len(neutral_pos)
if cur_n > DN_TARGET:
    drop = set(random.sample(neutral_pos, cur_n - DN_TARGET))
    new_rows = [r for i, r in enumerate(rows) if i not in drop]
    print(f'Downsample neutral: {cur_n} -> {DN_TARGET} (-{cur_n - DN_TARGET})')
else:
    new_rows = list(rows)
    print(f'neutral count {cur_n} <= {DN_TARGET}, no change')

print(f'Total: {len(rows)} -> {len(new_rows)}')

with open(f'{BASE}/go_emotions_train_downsample.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(new_rows)
print('saved to go_emotions_train_downsample.csv')
