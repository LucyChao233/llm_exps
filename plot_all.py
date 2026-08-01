"""
全量对比图: 7 个方法的 micro/macro 收敛曲线 + Test 集柱状图 + 训练损失。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import re, os

LOG_DIR = '/data2/yangzhichuan_workdir/small_workdir/emotion_project'

# ---- Parse training logs ----
def parse_epochs(path):
    ep_pat = re.compile(r'epoch (\d+) train_loss=([\d.]+) val_microF1=([\d.]+) val_macroF1=([\d.]+)')
    eps, losses, micros, macros = [], [], [], []
    if not os.path.exists(path):
        return eps, losses, micros, macros
    with open(path) as f:
        for line in f:
            m = ep_pat.search(line)
            if m:
                eps.append(int(m.group(1)))
                losses.append(float(m.group(2)))
                micros.append(float(m.group(3)))
                macros.append(float(m.group(4)))
    return eps, losses, micros, macros

# Colors & markers
CMAP = {
    'No Weights':      ('#2563eb', 'o'),
    'Class Weights':   ('#dc2626', 's'),
    'Focal Loss':      ('#16a34a', 'D'),
    'Smoothing':       ('#9333ea', '^'),
    'Staged':          ('#ea580c', 'v'),
    'Mixup':           ('#0891b2', 'p'),
    'Sampling':        ('#db2777', 'h'),
}

exp_data = {}
log_files = {
    'No Weights':    'train_noweights_ep5.log',
    'Class Weights': 'train_cw_ep5.log',
    'Focal Loss':    'train_focal_ep5.log',
    'Smoothing':     'train_smoothing_ep5.log',
    'Staged':        'train_staged_ep5.log',
    'Mixup':         'train_mixup_ep5.log',
    'Sampling':      'train_sampling_ep5.log',
}
for name, log in log_files.items():
    e, l, mi, ma = parse_epochs(f'{LOG_DIR}/{log}')
    if e:
        exp_data[name] = {'eps': e, 'loss': l, 'micro': mi, 'macro': ma,
                          'color': CMAP[name][0], 'marker': CMAP[name][1]}

# Test-set results (default + tuned)
TEST_RESULTS = {
    'No Weights':    (0.5804, 0.4298, 0.6033, 0.4871),
    'Class Weights': (0.4100, 0.3600, None, None),  # approx, no threshold tune
    'Focal Loss':    (0.5917, 0.5058, 0.5977, 0.5332),
    'Smoothing':     (0.5935, 0.4595, 0.5571, 0.5134),
    'Staged':        (0.5825, 0.4290, 0.5927, 0.4823),
    'Mixup':         (0.5876, 0.4845, 0.6032, 0.5326),
    'Sampling':      (0.5392, 0.5112, 0.5931, 0.5338),
}

# ---- Figure ----
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('GoEmotions RoBERTa-base: All 7 Methods Comparison',
             fontsize=15, fontweight='bold', y=0.99)

# (0,0) Micro-F1 curves
ax = axes[0, 0]
for name, d in exp_data.items():
    ax.plot(d['eps'], d['micro'], d['marker']+'-', color=d['color'],
            label=name, markersize=6, linewidth=1.8, alpha=0.9)
ax.set_xlabel('Epoch'); ax.set_ylabel('Val Micro-F1')
ax.set_title('Micro-F1 Convergence')
ax.set_xticks(range(5))
ax.legend(fontsize=6.5, loc='lower right', ncol=2)
ax.grid(True, alpha=0.25)

# (0,1) Macro-F1 curves
ax = axes[0, 1]
for name, d in exp_data.items():
    ax.plot(d['eps'], d['macro'], d['marker']+'-', color=d['color'],
            label=name, markersize=6, linewidth=1.8, alpha=0.9)
ax.set_xlabel('Epoch'); ax.set_ylabel('Val Macro-F1')
ax.set_title('Macro-F1 Convergence')
ax.set_xticks(range(5))
ax.legend(fontsize=6.5, loc='lower right', ncol=2)
ax.grid(True, alpha=0.25)

# (0,2) Train Loss curves
ax = axes[0, 2]
for name, d in exp_data.items():
    ax.plot(d['eps'], d['loss'], d['marker']+'-', color=d['color'],
            label=name, markersize=6, linewidth=1.8, alpha=0.9)
ax.set_xlabel('Epoch'); ax.set_ylabel('Train Loss')
ax.set_title('Train Loss')
ax.set_xticks(range(5))
ax.legend(fontsize=6.5, loc='upper right', ncol=2)
ax.grid(True, alpha=0.25)

# (1,0) Test Micro-F1 bar (default vs tuned)
ax = axes[1, 0]
names = list(TEST_RESULTS.keys())
x = np.arange(len(names))
w = 0.32
def_vals = [TEST_RESULTS[n][0] for n in names]
tun_vals = [TEST_RESULTS[n][2] if TEST_RESULTS[n][2] is not None else 0 for n in names]
b1 = ax.bar(x - w/2, def_vals, w, label='Default(0.5)', color='#93c5fd', edgecolor='#2563eb', linewidth=1)
b2 = ax.bar(x + w/2, tun_vals, w, label='Threshold Tuned', color='#fcd34d', edgecolor='#f59e0b', linewidth=1, hatch='///')
for i, (dv, tv) in enumerate(zip(def_vals, tun_vals)):
    if dv > 0:
        ax.text(i - w/2, dv + 0.008, f'{dv:.3f}', ha='center', fontsize=6.5, fontweight='bold', color='#1e40af')
    if tv > 0:
        ax.text(i + w/2, tv + 0.008, f'{tv:.3f}', ha='center', fontsize=6.5, fontweight='bold', color='#b45309')
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=7, rotation=20, ha='right')
ax.set_ylabel('Test Micro-F1')
ax.set_title('Test Set: Micro-F1')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.2, axis='y')
ax.set_ylim(0.3, 0.68)

# (1,1) Test Macro-F1 bar (default vs tuned)
ax = axes[1, 1]
def_vals_m = [TEST_RESULTS[n][1] for n in names]
tun_vals_m = [TEST_RESULTS[n][3] if TEST_RESULTS[n][3] is not None else 0 for n in names]
ax.bar(x - w/2, def_vals_m, w, label='Default(0.5)', color='#fca5a5', edgecolor='#dc2626', linewidth=1)
ax.bar(x + w/2, tun_vals_m, w, label='Threshold Tuned', color='#fcd34d', edgecolor='#f59e0b', linewidth=1, hatch='///')
for i, (dv, tv) in enumerate(zip(def_vals_m, tun_vals_m)):
    if dv > 0:
        ax.text(i - w/2, dv + 0.008, f'{dv:.3f}', ha='center', fontsize=6.5, fontweight='bold', color='#991b1b')
    if tv > 0:
        ax.text(i + w/2, tv + 0.008, f'{tv:.3f}', ha='center', fontsize=6.5, fontweight='bold', color='#b45309')
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=7, rotation=20, ha='right')
ax.set_ylabel('Test Macro-F1')
ax.set_title('Test Set: Macro-F1')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.2, axis='y')
ax.set_ylim(0.3, 0.6)

# (1,2) Delta Macro from threshold tuning
ax = axes[1, 2]
deltas = [TEST_RESULTS[n][3] - TEST_RESULTS[n][1] if TEST_RESULTS[n][3] is not None else 0 for n in names]
colors_bar = [CMAP[n][0] for n in names]
bars = ax.bar(names, deltas, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=0.5)
for i, d in enumerate(deltas):
    ax.text(i, d + 0.002 if d >= 0 else d - 0.015, f'{d:+.4f}', ha='center', fontsize=7.5, fontweight='bold')
ax.set_ylabel('Macro-F1 Gain from Threshold Tuning')
ax.set_title('Threshold Tuning: Macro Gain')
ax.set_xticklabels(names, fontsize=7, rotation=20, ha='right')
ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout(rect=[0, 0, 1, 0.97])
out = f'{LOG_DIR}/fig_all_7_methods.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved to', out)
