import os, argparse, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
import csv
from train_roberta import EmotionDataset, LABELS, N

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', default='roberta-base')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--max_len', type=int, default=128)
    ap.add_argument('--hf_endpoint', default='https://hf-mirror.com')
    args = ap.parse_args()
    os.environ['HF_ENDPOINT'] = args.hf_endpoint

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=N, problem_type='multi_label_classification')
    model.to(device); model.eval()

    val_ds = EmotionDataset(os.path.join(args.data_dir, 'go_emotions_val.csv'), tok, args.max_len)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=2)

    all_log, all_y = [], []
    with torch.no_grad():
        for b, y in val_dl:
            b = {k: v.to(device) for k, v in b.items()}
            all_log.append(model(**b).logits.cpu()); all_y.append(y)
    logits = torch.cat(all_log); labels = torch.cat(all_y)
    pred = (torch.sigmoid(logits) > 0.5).int().cpu().numpy()
    gt = labels.int().cpu().numpy()
    mic = f1_score(gt, pred, average='micro', zero_division=0)
    mac = f1_score(gt, pred, average='macro', zero_division=0)
    # per-label macro breakdown
    per = f1_score(gt, pred, average=None, zero_division=0)
    print(f'=== BEFORE TRAINING (pretrained roberta-base, zero-shot) ===')
    print(f'val_microF1={mic:.4f}  val_macroF1={mac:.4f}')
    print('-- per-label F1 (before training) --')
    for lab, f in zip(LABELS, per):
        print(f'{lab:18}{f:.3f}')

if __name__ == '__main__':
    main()
