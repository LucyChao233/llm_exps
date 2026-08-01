import os, argparse, numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_recall_fscore_support
import csv

LABELS = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']
N = len(LABELS)

class EmotionDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=128):
        self.texts, self.labels = [], []
        with open(path, encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                self.texts.append(row['text'])
                self.labels.append([int(row[c]) for c in LABELS])
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(self.labels[i], dtype=torch.float)

def micro_f1(logits, labels):
    pred = (torch.sigmoid(logits) > 0.5).int().cpu().numpy()
    gt = labels.int().cpu().numpy()
    return f1_score(gt, pred, average='micro', zero_division=0), f1_score(gt, pred, average='macro', zero_division=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', default='roberta-base')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max_len', type=int, default=128)
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--out', default='outputs/roberta-base')
    ap.add_argument('--hf_endpoint', default='https://hf-mirror.com')
    ap.add_argument('--use_class_weights', action='store_true', help='use pos_weight for imbalanced labels')
    ap.add_argument('--focal_loss', action='store_true', help='use Focal Loss instead of BCE')
    ap.add_argument('--focal_gamma', type=float, default=2.0, help='gamma for Focal Loss')
    ap.add_argument('--label_smoothing', type=float, default=0.0, help='label smoothing epsilon (0=off, 0.1=use 0.9/0.1 targets)')
    ap.add_argument('--train_csv', default='go_emotions_train.csv', help='training CSV filename in data_dir')
    args = ap.parse_args()

    os.environ['HF_ENDPOINT'] = args.hf_endpoint
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=N, problem_type='multi_label_classification')
    model.to(device)

    train_ds = EmotionDataset(os.path.join(args.data_dir, args.train_csv), tok, args.max_len)
    val_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_val.csv'), tok, args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=args.batch*2, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total*0.1), total)

    if args.focal_loss:
        # Focal Loss for multi-label: FL(pt) = -(1-pt)^gamma * log(pt)
        # pt = sigmoid(logits) for y=1, 1-sigmoid(logits) for y=0
        class FocalLoss(nn.Module):
            def __init__(self, gamma=2.0):
                super().__init__()
                self.gamma = gamma
            def forward(self, logits, targets):
                bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
                pt = torch.exp(-bce)  # pt = sigmoid(logits) when y=1, 1-sigmoid when y=0
                focal = ((1 - pt) ** self.gamma) * bce
                return focal.mean()
        loss_fn = FocalLoss(gamma=args.focal_gamma)
        print(f'Using Focal Loss (gamma={args.focal_gamma})')
    elif args.use_class_weights:
        # 统计每个标签正例数 -> pos_weight = (N - count) / count
        counts = [0]*N
        n_rows = 0
        with open(os.path.join(args.data_dir, 'go_emotions_train.csv'), encoding='utf-8') as f:
            for row in csv.DictReader(f):
                n_rows += 1
                for i, c in enumerate(LABELS):
                    counts[i] += int(row[c])
        pos_weight = torch.tensor([(n_rows - c) / max(c, 1) for c in counts],
                                  dtype=torch.float, device=device)
        print('pos_weight (head/tail):',
              f'{pos_weight[LABELS.index("neutral")]:.2f}',
              f'{pos_weight[LABELS.index("grief")]:.2f}')
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(args.epochs):
        model.train(); tot=0; n=0
        for i, (b, y) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}; y = y.to(device)
            # Label smoothing: y_smooth = y*(1-eps) + eps/2  (0->eps, 1->1-eps)
            if args.label_smoothing > 0:
                y = y * (1 - args.label_smoothing) + args.label_smoothing / 2
            opt.zero_grad()
            logits = model(**b).logits
            loss = loss_fn(logits, y)
            loss.backward(); opt.step(); sched.step()
            tot += loss.item()*y.size(0); n += y.size(0)
            if i % 100 == 0:
                print(f'  ep{ep} step{i} loss={loss.item():.4f}')
        # eval
        model.eval(); all_log, all_y = [], []
        with torch.no_grad():
            for b, y in val_dl:
                b = {k: v.to(device) for k, v in b.items()}
                all_log.append(model(**b).logits.cpu()); all_y.append(y)
        mic, mac = micro_f1(torch.cat(all_log), torch.cat(all_y))
        print(f'=== epoch {ep} train_loss={tot/n:.4f} val_microF1={mic:.4f} val_macroF1={mac:.4f} ===')

    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    print('saved to', args.out)

if __name__ == '__main__':
    main()
