import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re

LOGS = {
    'No Weights (5ep)': '/data2/yangzhichuan_workdir/small_workdir/emotion_project/train_noweights_ep5.log',
    'Class Weights (5ep)': '/data2/yangzhichuan_workdir/small_workdir/emotion_project/train_cw_ep5.log',
}

# parse epoch summary lines
ep_pat = re.compile(r'epoch (\d+) train_loss=([\d.]+) val_microF1=([\d.]+) val_macroF1=([\d.]+)')
# parse step loss lines for training loss curve
step_pat = re.compile(r'ep(\d+) step(\d+) loss=([\d.]+)')

data = {}
for name, path in LOGS.items():
    epochs = []
    steps = []  # (global_step, loss, ep)
    with open(path) as f:
        for line in f:
            m = ep_pat.search(line)
            if m:
                epochs.append({
                    'ep': int(m.group(1)),
                    'loss': float(m.group(2)),
                    'micro': float(m.group(3)),
                    'macro': float(m.group(4)),
                })
            m2 = step_pat.search(line)
            if m2:
                ep = int(m2.group(1))
                s = int(m2.group(2))
                loss = float(m2.group(3))
                # approximate global step: ep * 1357 + step (1357 steps/epoch)
                gs = ep * 1357 + s
                steps.append((gs, loss))
    data[name] = {'epochs': epochs, 'steps': steps}

COLORS = {'No Weights (5ep)': '#2563eb', 'Class Weights (5ep)': '#dc2626'}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('GoEmotions RoBERTa-base: Class Weights vs No Weights (5 Epochs)',
             fontsize=14, fontweight='bold', y=0.98)

# --- (0,0) micro-F1 per epoch ---
ax = axes[0, 0]
for name, d in data.items():
    eps = [e['ep'] for e in d['epochs']]
    vals = [e['micro'] for e in d['epochs']]
    ax.plot(eps, vals, 'o-', color=COLORS[name], label=name, markersize=7, linewidth=2)
    for e, v in zip(eps, vals):
        ax.annotate(f'{v:.3f}', (e, v), textcoords="offset points",
                    xytext=(0, 8), fontsize=7, ha='center', color=COLORS[name])
ax.set_xlabel('Epoch'); ax.set_ylabel('Val Micro-F1')
ax.set_title('Micro-F1 (overall accuracy)')
ax.set_xticks(range(5))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(0.25, 0.65)

# --- (0,1) macro-F1 per epoch ---
ax = axes[0, 1]
for name, d in data.items():
    eps = [e['ep'] for e in d['epochs']]
    vals = [e['macro'] for e in d['epochs']]
    ax.plot(eps, vals, 's-', color=COLORS[name], label=name, markersize=7, linewidth=2)
    for e, v in zip(eps, vals):
        ax.annotate(f'{v:.3f}', (e, v), textcoords="offset points",
                    xytext=(0, 8), fontsize=7, ha='center', color=COLORS[name])
ax.set_xlabel('Epoch'); ax.set_ylabel('Val Macro-F1')
ax.set_title('Macro-F1 (稀疏类痛点指标)')
ax.set_xticks(range(5))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(0.1, 0.5)

# --- (1,0) epoch-level train loss ---
ax = axes[1, 0]
for name, d in data.items():
    eps = [e['ep'] for e in d['epochs']]
    vals = [e['loss'] for e in d['epochs']]
    ax.plot(eps, vals, 'D-', color=COLORS[name], label=name, markersize=7, linewidth=2)
    for e, v in zip(eps, vals):
        ax.annotate(f'{v:.4f}', (e, v), textcoords="offset points",
                    xytext=(0, 10), fontsize=7, ha='center', color=COLORS[name])
ax.set_xlabel('Epoch'); ax.set_ylabel('Train Loss')
ax.set_title('Epoch-level Train Loss')
ax.set_xticks(range(5))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# --- (1,1) step-level train loss ---
ax = axes[1, 1]
for name, d in data.items():
    gs = [s[0] for s in d['steps']]
    ls = [s[1] for s in d['steps']]
    ax.plot(gs, ls, color=COLORS[name], label=name, linewidth=1, alpha=0.8)
ax.set_xlabel('Global Step (sampled every 100 steps)')
ax.set_ylabel('Train Loss (per-step)')
ax.set_title('Step-level Train Loss')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out = '/data2/yangzhichuan_workdir/small_workdir/emotion_project/fig_cw_vs_noweights.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved to', out)
