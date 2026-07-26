"""Prompt 消融实验：对比不同 prompt 策略在 ARC-Challenge 上的零样本效果。

对比方案:
  1. raw: 原始 prompt (Question/Options/Answer)
  2. direct: 加指令要求直接输出字母
  3. think_then_answer: 先思考再给答案（利用推理能力）
  4. cot: Chain-of-Thought
  5. fewshot: 3-shot 示例
"""
import torch, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

MODEL_PATH = "/data2/yangzhichuan_workdir/small_workdir/Qwen3.5-4B"
DEVICE = "cuda:0"
N_SAMPLES = 100


def format_arc(question, choices):
    letters = choices['label']; texts = choices['text']
    return "\n".join([f"{l}. {t}" for l, t in zip(letters, texts)])


PROMPTS = {
    "raw": lambda q, c: f"Question: {q}\nOptions:\n{format_arc(q, c)}\nAnswer:",
    "direct": lambda q, c: f"Read the question and options. Output ONLY the letter of the correct answer (A, B, C, or D). Do not explain.\n\nQuestion: {q}\nOptions:\n{format_arc(q, c)}\nAnswer:",
    "think_then_answer": lambda q, c: f"Think step by step, then give the final answer as a single letter.\n\nQuestion: {q}\nOptions:\n{format_arc(q, c)}\nAnswer:",
    "cot": lambda q, c: f"Let's think step by step.\n\nQuestion: {q}\nOptions:\n{format_arc(q, c)}\nReasoning:",
    "fewshot": lambda q, c: (
        "Answer each question with a single letter (A, B, C, or D).\n\n"
        "Example 1:\nQuestion: Which planet is closest to the Sun?\nOptions:\nA. Venus\nB. Earth\nC. Mercury\nD. Mars\nAnswer: C\n\n"
        "Example 2:\nQuestion: What gas do plants absorb from the atmosphere?\nOptions:\nA. Oxygen\nB. Nitrogen\nC. Carbon dioxide\nD. Hydrogen\nAnswer: C\n\n"
        "Example 3:\nQuestion: How many continents are there on Earth?\nOptions:\nA. 5\nB. 6\nC. 7\nD. 8\nAnswer: C\n\n"
        f"Now answer:\nQuestion: {q}\nOptions:\n{format_arc(q, c)}\nAnswer:"
    ),
}


@torch.inference_mode()
def evaluate(prompt_name, prompt_fn, model, tok, ds):
    correct = 0
    for i, r in enumerate(tqdm(ds, desc=prompt_name)):
        if i >= N_SAMPLES:
            break
        prompt = prompt_fn(r["question"], r["choices"])
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(DEVICE)
        out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].size(1):], skip_special_tokens=True).strip()
        # 找最后一个 A/B/C/D
        pred = None
        for ch in reversed(gen.upper()):
            if ch in 'ABCD':
                pred = ch
                break
        ok = (pred == r["answerKey"].upper())
        correct += ok
    acc = correct / N_SAMPLES
    print(f"[{prompt_name}] acc={acc:.4f} (n={N_SAMPLES})", flush=True)
    return acc


def main():
    print(f"[load] {MODEL_PATH}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16,
                                                  device_map=DEVICE, attn_implementation="sdpa")

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")

    results = {}
    for name, fn in PROMPTS.items():
        acc = evaluate(name, fn, model, tok, ds)
        results[name] = acc

    # 与 SFT 结果对比
    print("\n=== 汇总 ===")
    print(f"{'方法':<25} {'ARC val (100题)':>15}")
    print("-" * 42)
    for name, acc in results.items():
        print(f"{name:<25} {acc:>14.1%}")
    # SFT 结果（从已有 result.json 读取）
    sft_path = "results/out_reasoning_sft_4b/result.json"
    if os.path.exists(sft_path):
        sft = json.load(open(sft_path))
        sft_acc = sft["metrics"]["arc/validation"]["accuracy"]
        print(f"{'LoRA SFT (2k条, 299题)':<25} {sft_acc:>14.1%}")

    os.makedirs("results/out_prompt_ablation", exist_ok=True)
    json.dump(results, open("results/out_prompt_ablation/result.json", "w"), indent=2)


if __name__ == "__main__":
    main()
