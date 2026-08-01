"""分阶段训练: 3 epoch 全量 + 冻结 backbone + 2 epoch 分类头"""
import os, argparse, numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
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
        self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(self.labels[i], dtype=torch.float)

def micro_f1(logits, labels):
    pred = (torch.sigmoid(logits) > 0.5).int().cpu().numpy()
    gt = labels.int().cpu().numpy()
    return f1_score(gt, pred, average='micro', zero_division=0), f1_score(gt, pred, average='macro', zero_division=0)

def run_eval(model, dl, device):
    model.eval(); all_log, all_y = [], []
    with torch.no_grad():
        for b, y in dl:
            b = {k: v.to(device) for k, v in b.items()}
            all_log.append(model(**b).logits.cpu()); all_y.append(y)
    return micro_f1(torch.cat(all_log), torch.cat(all_y))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lr_head', type=float, default=1e-4)
    ap.add_argument('--max_len', type=int, default=128)
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--out', default='outputs/roberta-base-staged')
    ap.add_argument('--hf_endpoint', default='https://hf-mirror.com')
    ap.add_argument('--freeze_after', type=int, default=3, help='epochs to freeze backbone after')
    args = ap.parse_args()
    os.environ['HF_ENDPOINT'] = args.hf_endpoint
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    tok = AutoTokenizer.from_pretrained('roberta-base')
    model = AutoModelForSequenceClassification.from_pretrained('roberta-base', num_labels=N, problem_type='multi_label_classification')
    model.to(device)

    train_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_train.csv'), tok, args.max_len)
    val_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_val.csv'), tok, args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=args.batch*2, num_workers=2)

    loss_fn = nn.BCEWithLogitsLoss()

    # Phase 1: full training
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total1 = len(train_dl) * args.freeze_after
    sched = get_linear_schedule_with_warmup(opt, int(total1*0.1), total1)

    for ep in range(args.freeze_after):
        model.train(); tot=0; n=0
        for i, (b, y) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}; y = y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(**b).logits, y)
            loss.backward(); opt.step(); sched.step()
            tot += loss.item()*y.size(0); n += y.size(0)
            if i % 100 == 0:
                print(f'  [phase1] ep{ep} step{i} loss={loss.item():.4f}')
        mic, mac = run_eval(model, val_dl, device)
        print(f'=== [phase1] epoch {ep} train_loss={tot/n:.4f} val_microF1={mic:.4f} val_macroF1={mac:.4f} ===')

    # Phase 2: freeze backbone, train classifier head only
    print('--- Freezing backbone, training head ---')
    for name, param in model.named_parameters():
        if 'classifier' not in name:
            param.requires_grad = False
    opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_head)
    total2 = len(train_dl) * (args.epochs - args.freeze_after)
    sched2 = get_linear_schedule_with_warmup(opt2, int(total2*0.1), total2)

    for ep in range(args.freeze_after, args.epochs):
        model.train(); tot=0; n=0
        for i, (b, y) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}; y = y.to(device)
            opt2.zero_grad()
            loss = loss_fn(model(**b).logits, y)
            loss.backward(); opt2.step(); sched2.step()
            tot += loss.item()*y.size(0); n += y.size(0)
            if i % 100 == 0:
                print(f'  [phase2] ep{ep} step{i} loss={loss.item():.4f}')
        mic, mac = run_eval(model, val_dl, device)
        print(f'=== [phase2] epoch {ep} train_loss={tot/n:.4f} val_microF1={mic:.4f} val_macroF1={mac:.4f} ===')

    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    print('saved to', args.out)

if __name__ == '__main__':
    main()
