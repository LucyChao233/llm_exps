"""逐类阈值搜索: 对 noweights-ep5 模型,在 val 上每类 grid search 最优 threshold,
   用最优阈值测 test 集,对比默认 0.5。"""
import os, csv, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from train_roberta import EmotionDataset, LABELS, N

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', default='outputs/roberta-base-noweights-ep5')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--hf_endpoint', default='https://hf-mirror.com')
    args = ap.parse_args()
    os.environ['HF_ENDPOINT'] = args.hf_endpoint

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    # load val
    val_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_val.csv'), tok, 128)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=2)
    all_log, all_y = [], []
    with torch.no_grad():
        for b, y in val_dl:
            b = {k: v.to(device) for k, v in b.items()}
            all_log.append(model(**b).logits.cpu()); all_y.append(y)
    logits_val = torch.cat(all_log).cpu().numpy()
    gt_val = torch.cat(all_y).int().cpu().numpy()
    probs_val = 1 / (1 + np.exp(-logits_val))  # sigmoid

    # grid search per label on val
    thresholds = np.linspace(0.05, 0.95, 19)  # 0.05 step
    best_th = np.full(N, 0.5)
    for i, lab in enumerate(LABELS):
        best_f1 = -1
        for th in thresholds:
            pred = (probs_val[:, i] >= th).astype(int)
            f1 = f1_score(gt_val[:, i], pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1; best_th[i] = th
    print(f'Default(0.5) val micro={f1_score(gt_val, (probs_val>=0.5).astype(int), average="micro", zero_division=0):.4f} '
          f'macro={f1_score(gt_val, (probs_val>=0.5).astype(int), average="macro", zero_division=0):.4f}')

    # apply best thresholds on val (just for sanity)
    pred_val = np.column_stack([(probs_val[:, i] >= best_th[i]).astype(int) for i in range(N)])
    print(f'Tuned  val micro={f1_score(gt_val, pred_val, average="micro", zero_division=0):.4f} '
          f'macro={f1_score(gt_val, pred_val, average="macro", zero_division=0):.4f}')

    # load test
    test_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_test.csv'), tok, 128)
    test_dl = DataLoader(test_ds, batch_size=args.batch, num_workers=2)
    all_log, all_y = [], []
    with torch.no_grad():
        for b, y in test_dl:
            b = {k: v.to(device) for k, v in b.items()}
            all_log.append(model(**b).logits.cpu()); all_y.append(y)
    logits_te = torch.cat(all_log).cpu().numpy()
    gt_te = torch.cat(all_y).int().cpu().numpy()
    probs_te = 1 / (1 + np.exp(-logits_te))

    # default 0.5 vs tuned
    pred_def = (probs_te >= 0.5).astype(int)
    pred_tun = np.column_stack([(probs_te[:, i] >= best_th[i]).astype(int) for i in range(N)])
    mic_def = f1_score(gt_te, pred_def, average='micro', zero_division=0)
    mac_def = f1_score(gt_te, pred_def, average='macro', zero_division=0)
    mic_tun = f1_score(gt_te, pred_tun, average='micro', zero_division=0)
    mac_tun = f1_score(gt_te, pred_tun, average='macro', zero_division=0)

    print(f'\n=== TEST SET ===')
    print(f'Default(0.5): micro={mic_def:.4f}  macro={mac_def:.4f}')
    print(f'Tuned       : micro={mic_tun:.4f}  macro={mac_tun:.4f}')
    print(f'Delta       : micro={mic_tun-mic_def:+.4f}  macro={mac_tun-mac_def:+.4f}')

    # per-label breakdown
    per_def = f1_score(gt_te, pred_def, average=None, zero_division=0)
    per_tun = f1_score(gt_te, pred_tun, average=None, zero_division=0)
    print(f'\n{"label":18} {"default":>7} {"tuned":>7} {"delta":>7} {"threshold":>9}')
    print('-' * 55)
    for i, lab in enumerate(LABELS):
        delta = per_tun[i] - per_def[i]
        print(f'{lab:18} {per_def[i]:7.4f} {per_tun[i]:7.4f} {delta:+7.4f} {best_th[i]:9.2f}')

    # save thresholds
    with open('thresholds_tuned.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label', 'threshold', 'f1_default', 'f1_tuned'])
        for i, lab in enumerate(LABELS):
            w.writerow([lab, f'{best_th[i]:.4f}', f'{per_def[i]:.4f}', f'{per_tun[i]:.4f}'])
    print('\nthresholds saved to thresholds_tuned.csv')

if __name__ == '__main__':
    main()
