import os, argparse, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', default='outputs/roberta-base')
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--threshold', type=float, default=0.5)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
    print(f"已加载模型 {args.model_dir},输入文本(空行结束):")
    while True:
        try:
            text = input(">> ").strip()
        except EOFError:
            break
        if not text:
            break
        enc = tok(text, return_tensors='pt', truncation=True, max_length=128).to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(**enc).logits)[0].cpu().numpy()
        preds = [(LABELS[i], float(probs[i])) for i in range(len(LABELS)) if probs[i] >= args.threshold]
        preds.sort(key=lambda x: -x[1])
        if preds:
            print("  预测:", ", ".join(f"{l}={p:.2f}" for l, p in preds))
        else:
            print("  预测: (无, 所有类别 < %.2f)" % args.threshold)

if __name__ == '__main__':
    main()
