"""Qwen3-VL-8B 在 ChartQA 上的 GRPO 训练（视觉 RL）

核心差异 vs GSM8K GRPO：
  - 输入是图片+文本，不是纯文本
  - 奖励函数针对 ChartQA 混合答案（数字/YesNo/颜色/类别）
  - 用 VL 模型生成，reward 评估 relaxed match

奖励函数设计（针对 ChartQA）：
  1. 提取预测中的最终答案（启发式）
  2. relaxed match：数字精确 / 数字模糊(±1e-4) / 字符串包含 / Yes/No匹配
  3. 正确 = +1.0，错误 = -0.5（不设 -1 避免 dead group 过多）
  4. 格式奖励：答案非空 +0.2
"""
import os, re, json, argparse, random
import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers.optimization import Adafactor, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ---------- 奖励函数 ----------
def extract_final_answer(text: str) -> str:
    """从 ChartQA 生成文本中提取最终答案。
    启发式：取最后一行非空文本，或最后一个逗号/句号后的内容。
    """
    text = text.strip()
    if not text:
        return ""
    # 尝试取最后一行
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        return lines[-1].rstrip(".")
    return text.rstrip(".")


def relaxed_match(pred: str, golds: list) -> float:
    """ChartQA relaxed accuracy 评分。返回 0.0 或 1.0。"""
    pred = pred.strip().rstrip(".")
    for g in golds:
        g = str(g).strip().rstrip(".")
        if not pred or not g:
            continue
        # 精确匹配
        if pred.lower() == g.lower():
            return 1.0
        # 数字宽松匹配
        try:
            pn = float(pred.replace(",", "").replace("%", ""))
            gn = float(g.replace(",", "").replace("%", ""))
            if abs(pn - gn) < 1e-4:
                return 1.0
        except (ValueError, TypeError):
            pass
        # 字符串包含（双向）
        if pred.lower() in g.lower() or g.lower() in pred.lower():
            return 1.0
        # Yes/No 变体
        yes_variants = {"yes", "y", "true", "t"}
        no_variants = {"no", "n", "false", "f"}
        if pred.lower() in yes_variants and g.lower() in yes_variants:
            return 1.0
        if pred.lower() in no_variants and g.lower() in no_variants:
            return 1.0
    return 0.0


def compute_reward(text: str, golds: list) -> float:
    """ChartQA GRPO reward：
    - 正确答案: +1.0
    - 错误答案（非空）: -0.5（避免 dead group 过多）
    - 空答案: -1.0
    - 格式奖励: 答案非空 +0.2
    """
    ans = extract_final_answer(text)
    if not ans:
        return -1.0  # 空答案严重惩罚
    correct = relaxed_match(ans, golds)
    if correct > 0:
        return 1.2  # 正确 + 格式
    else:
        return -0.3  # 错误但非空（轻微惩罚，鼓励探索）


# ---------- logprob ----------
def compute_per_token_logps(model, out_ids, comp_start, pad_id, chunk=0):
    attn = (out_ids != pad_id).long()
    pos = (attn.cumsum(-1) - 1).clamp(min=0)

    def _block(ids_c, am_c, pos_c):
        logits = model(input_ids=ids_c, attention_mask=am_c, position_ids=pos_c).logits[:, :-1]
        target = ids_c[:, 1:]
        logp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                reduction="none").reshape(ids_c.size(0), -1)
        comp_logp = logp[:, comp_start - 1:]
        comp_mask = (ids_c[:, comp_start:] != pad_id).float()
        return comp_logp, comp_mask

    N = out_ids.size(0)
    if chunk and chunk < N:
        lps, mks = [], []
        for s in range(0, N, chunk):
            lp, mk = _block(out_ids[s:s + chunk], attn[s:s + chunk], pos[s:s + chunk])
            lps.append(lp)
            mks.append(mk)
        return torch.cat(lps, 0), torch.cat(mks, 0)
    return _block(out_ids, attn, pos)


# ---------- 数据 ----------
def load_chartqa_data(n_prompts, seed=0):
    ds = load_dataset("HuggingFaceM4/ChartQA", split="train")
    if n_prompts and n_prompts < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n_prompts))
    items = []
    for r in ds:
        items.append((r["image"].convert("RGB"), r["query"], r["label"]))
    return items


# ---------- 评测 ----------
@torch.inference_mode()
def evaluate(model, processor, device, split="val", max_samples=500, max_new_tokens=128):
    model.eval()
    ds = load_dataset("HuggingFaceM4/ChartQA", split=split)
    if max_samples and max_samples < len(ds):
        ds = ds.select(range(max_samples))
    correct = total = 0
    for r in tqdm(ds, desc=f"eval {split}"):
        image = r["image"].convert("RGB")
        query = r["query"]
        golds = r["label"]
        messages = [{"role": "user",
                     "content": [{"type": "image", "image": image},
                                 {"type": "text", "text": f"Answer: {query}"}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id,
                             eos_token_id=processor.tokenizer.eos_token_id)
        prompt_len = enc["input_ids"].size(1)
        gen = processor.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
        ans = extract_final_answer(gen)
        ok = relaxed_match(ans, golds)
        correct += ok
        total += 1
        if total % 100 == 0:
            print(f"[eval] {total} done, running acc={correct / total:.4f}", flush=True)
    acc = correct / total
    print(f"[eval] {split} relaxed_accuracy={acc:.4f} (n={total})", flush=True)
    return dict(relaxed_accuracy=acc, n=total)


# ---------- GRPO ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_prompts", type=int, default=600)
    ap.add_argument("--G", type=int, default=4, help="group size")
    ap.add_argument("--batch", type=int, default=4, help="prompts per update")
    ap.add_argument("--gen", type=int, default=128, help="max new tokens")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coeff")
    ap.add_argument("--eps", type=float, default=0.2, help="PPO clip")
    ap.add_argument("--inner", type=int, default=2, help="inner epochs")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gen_eval", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--no_ref", action="store_true")
    args = ap.parse_args()
    device = args.device
    os.makedirs(args.out, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    pad_id = processor.tokenizer.pad_token_id
    eos_list = [processor.tokenizer.eos_token_id]

    items = load_chartqa_data(args.n_prompts)
    random.shuffle(items)
    print(f"[grpo] prompts={len(items)} G={args.G} batch={args.batch} gen={args.gen} "
          f"lr={args.lr} beta={args.beta}", flush=True)

    from peft import LoraConfig, get_peft_model, TaskType
    policy = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
    # LoRA: 只训练少量参数，大幅降低 GRPO 显存
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "o_proj"], lora_dropout=0.05)
    policy = get_peft_model(policy, lora_config)
    policy.print_trainable_parameters()
    if args.grad_ckpt:
        policy.gradient_checkpointing_enable()
    ref = None
    if not args.no_ref:
        ref = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa").eval()
        for p in ref.parameters():
            p.requires_grad = False

    opt = Adafactor(filter(lambda p: p.requires_grad, policy.parameters()), lr=args.lr,
                    relative_step=False, scale_parameter=False, warmup_init=False)
    steps = len(items) // args.batch
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, steps // 5), num_training_steps=steps)

    history = []
    for step_idx in range(steps):
        batch_items = items[step_idx * args.batch:(step_idx + 1) * args.batch]

        # 为每个 prompt 构造 VL 输入
        all_texts = []
        all_images = []
        golds_list = []
        for image, query, golds in batch_items:
            messages = [{"role": "user",
                         "content": [{"type": "image", "image": image},
                                     {"type": "text", "text": f"Answer: {query}"}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            all_texts.append(text)
            all_images.append(image)
            golds_list.append(golds)

        # tokenize（每个样本独立，因为图片不同）
        input_ids_list = []
        attention_mask_list = []
        pixel_values_list = []
        image_grid_thw_list = []
        for text, img in zip(all_texts, all_images):
            enc = processor(text=[text], images=[img], return_tensors="pt", padding=True)
            input_ids_list.append(enc["input_ids"][0])
            attention_mask_list.append(enc.get("attention_mask", torch.ones_like(enc["input_ids"][0]))[0])
            if "pixel_values" in enc:
                pixel_values_list.append(enc["pixel_values"])
            if "image_grid_thw" in enc:
                image_grid_thw_list.append(enc["image_grid_thw"])

        # pad input_ids 到相同长度
        max_len = max(ids.size(0) for ids in input_ids_list)
        padded_ids = torch.full((len(input_ids_list), max_len), pad_id, dtype=torch.long)
        padded_am = torch.zeros((len(input_ids_list), max_len), dtype=torch.long)
        for i, (ids, am) in enumerate(zip(input_ids_list, attention_mask_list)):
            L = ids.size(0)
            padded_ids[i, :L] = ids
            padded_am[i, :L] = am

        L_prompt = max_len
        pixel_vals = torch.cat(pixel_values_list, dim=0) if pixel_values_list else None
        img_thw = torch.cat(image_grid_thw_list, dim=0) if image_grid_thw_list else None

        # 生成 G 个 rollout per prompt
        policy.eval()
        with torch.no_grad():
            all_outs = []
            for _ in range(args.G):
                out = policy.generate(
                    input_ids=padded_ids.to(device),
                    attention_mask=padded_am.to(device),
                    pixel_values=pixel_vals.to(device) if pixel_vals is not None else None,
                    image_grid_thw=img_thw.to(device) if img_thw is not None else None,
                    max_new_tokens=args.gen, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p,
                    pad_token_id=pad_id, eos_token_id=eos_list,
                )
                all_outs.append(out.cpu())
            # [G, B, L'] -> [B*G, L']（不同 rollout 可能长度不同，pad 到 max）
            max_out_len = max(o.size(1) for o in all_outs)
            padded_outs = []
            for o in all_outs:
                if o.size(1) < max_out_len:
                    o = torch.cat([o, torch.full((o.size(0), max_out_len - o.size(1)), pad_id, dtype=o.dtype)], dim=1)
                padded_outs.append(o)
            all_outs = torch.cat([o.unsqueeze(0) for o in padded_outs], dim=0)  # [G, B, L']
            B, G = args.batch, args.G
            all_outs = all_outs.permute(1, 0, 2).reshape(B * G, -1)  # [B*G, L']

        # 计算 reward
        rewards = []
        for i in range(all_outs.size(0)):
            comp = all_outs[i, max_len:]
            txt = processor.tokenizer.decode(comp, skip_special_tokens=True)
            g_idx = i // G
            r = compute_reward(txt, golds_list[g_idx])
            rewards.append(r)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)

        # group advantage
        Bg = rewards.reshape(B, G)
        mean = Bg.mean(1, keepdim=True)
        std = Bg.std(1, keepdim=True).clamp(min=1e-4)
        adv = ((Bg - mean) / std).reshape(-1)

        # log probabilities
        comp_start = max_len
        all_outs_dev = all_outs.to(device)
        with torch.no_grad():
            old_logp, comp_mask = compute_per_token_logps(policy, all_outs_dev, comp_start, pad_id, args.chunk)
            if ref is not None:
                ref_logp, _ = compute_per_token_logps(ref, all_outs_dev, comp_start, pad_id, args.chunk)
            else:
                ref_logp = old_logp
        mean_reward = rewards.mean().item()
        n_dead = (std.squeeze() <= 1e-4).sum().item()

        # PPO update
        policy.train()
        tot_loss = 0.0
        for _ in range(args.inner):
            new_logp, _ = compute_per_token_logps(policy, all_outs_dev, comp_start, pad_id, args.chunk)
            ratio = torch.exp(new_logp - old_logp)
            logr = ref_logp - new_logp
            kl = torch.exp(logr) - logr - 1
            adv_b = adv.unsqueeze(1)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1 - args.eps, 1 + args.eps) * adv_b
            per_token_loss = -torch.min(surr1, surr2) + args.beta * kl
            seq_len = comp_mask.sum(1).clamp(min=1)
            loss = ((per_token_loss * comp_mask).sum(1) / seq_len).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss = loss.item()

        history.append(dict(step=step_idx, mean_reward=mean_reward, loss=tot_loss, n_dead=n_dead))
        print(f"[grpo] step {step_idx}/{steps} mean_reward={mean_reward:.3f} "
              f"loss={tot_loss:.4f} dead={n_dead}/{B}", flush=True)

    # 保存 & 评测
    policy.save_pretrained(os.path.join(args.out, "model"))
    processor.save_pretrained(os.path.join(args.out, "model"))
    print(f"[grpo] model saved -> {args.out}/model", flush=True)

    try:
        m = evaluate(policy, processor, device, split="val", max_samples=args.eval_samples, max_new_tokens=args.gen_eval)
        print(f"[grpo] chartqa val relaxed_accuracy={m['relaxed_accuracy']:.4f}", flush=True)
    except Exception as e:
        print(f"[grpo] eval crashed: {e!r}", flush=True)
        m = dict(relaxed_accuracy=None, n=args.eval_samples, error=str(e))

    json.dump(dict(metrics=m, history=history, config=dict(
        G=args.G, batch=args.batch, n_prompts=args.n_prompts, gen=args.gen, lr=args.lr, beta=args.beta)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
