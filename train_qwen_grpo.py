"""Qwen2.5-0.5B 在 GSM8K 上的 GRPO 训练 (verifiable reward).

- reward = 答案正确? 1 : 0, 含 "####" 额外 +0.1
- group relative advantage: (r - mean(r_group)) / std(r_group)
- policy loss: clipped PPO surrogate + beta * KL(ref || policy)
从 base 权重直接 RL (无 SFT 冷启动), 与 SFT 各方案公平对比。
"""
import os, re, json, argparse, random
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from transformers.optimization import Adafactor
from torch.optim import AdamW

DEVICE = "cuda:2"
BASE_MODEL = "Qwen2.5-0.5B"
TRAIN_PQ = "gsm8k/main/train-00000-of-00001.parquet"
TEST_PQ = "gsm8k/main/test-00000-of-00001.parquet"


def load_causal_model(path, **kw):
    """自动检测模型类型, 支持 qwen3_vl (纯文本 forward 兼容)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration.from_pretrained(path, **kw)
    return AutoModelForCausalLM.from_pretrained(path, **kw)


def extract_num(text):
    m = re.findall(r"####\s*([-\$]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace("$", "").replace(",", "").strip()
    m = re.findall(r"([-\$]?[\d,]+(?:\.\d+)?)", text)
    return m[-1].replace("$", "").replace(",", "").strip() if m else None


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


# ---------- 数据 ----------
def load_data(n_prompts, seed=0):
    df = pd.read_parquet(TRAIN_PQ)
    if n_prompts and n_prompts < len(df):
        df = df.sample(n=n_prompts, random_state=seed).reset_index(drop=True)
    items = []
    for _, r in df.iterrows():
        q, a = r["question"].strip(), r["answer"].strip()
        g = extract_num(a)
        items.append((q, g))
    return items


# ---------- logprob (per-token, simple_GRPO 风格) ----------
def compute_per_token_logps(model, out_ids, comp_start, pad_id, chunk=0):
    """返回 completion 区间的 per-token logp [N, Tc] 与 mask [N, Tc].
    chunk>0 时按 batch 维分块前向, 显存随 chunk 而非 B*G 缩放 (结果不变)."""
    attn = (out_ids != pad_id).long()
    pos = (attn.cumsum(-1) - 1).clamp(min=0)   # 左 padding 下修正 RoPE 绝对位置

    def _block(ids_c, am_c, pos_c):
        logits = model(input_ids=ids_c, attention_mask=am_c, position_ids=pos_c).logits[:, :-1]
        target = ids_c[:, 1:]
        logp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                reduction="none").reshape(ids_c.size(0), -1)
        # completion 区间: 预测 out_ids[:, comp_start:] 的 logp = logp[:, comp_start-1:]
        comp_logp = logp[:, comp_start - 1:]
        comp_mask = (ids_c[:, comp_start:] != pad_id).float()
        return comp_logp, comp_mask

    N = out_ids.size(0)
    if chunk and chunk < N:
        lps, mks = [], []
        for s in range(0, N, chunk):
            lp, mk = _block(out_ids[s:s+chunk], attn[s:s+chunk], pos[s:s+chunk])
            lps.append(lp); mks.append(mk)
        return torch.cat(lps, 0), torch.cat(mks, 0)
    return _block(out_ids, attn, pos)


# ---------- 评估 ----------
@torch.inference_mode()
def evaluate(model, tok, parquet, max_samples=300, max_new_tokens=384):
    # Qwen3-VL 在 gradient_checkpointing 开启状态下调用 generate 会触发
    # SDPA "Key and Value must have the same sequence length" 崩溃, 故 eval 前关闭.
    model.gradient_checkpointing_disable()
    model.eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [tok.eos_token_id, im_end] if im_end is not None else [tok.eos_token_id]
    df = pd.read_parquet(parquet)
    exact = total = 0
    for i, (_, r) in enumerate(df.iterrows()):
        if max_samples and i >= max_samples:
            break
        q, graw = r["question"].strip(), r["answer"].strip()
        gid = to_float(extract_num(graw))
        ids = tok.apply_chat_template([{"role": "user", "content": q}],
                                      add_generation_prompt=True, return_tensors="pt").to(DEVICE)
        am = (ids != tok.pad_token_id).long()
        out = model.generate(ids, attention_mask=am, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        pid = to_float(extract_num(gen))
        ok = gid is not None and pid is not None and abs(gid - pid) < 1e-6
        exact += ok
        total += 1
        if total % 50 == 0:
            print(f"[grpo-eval] {total} done, running acc={exact/total:.3f}")
    return dict(exact_match=exact / total, n=total)


# ---------- GRPO 训练 ----------
def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_prompts", type=int, default=1200)
    ap.add_argument("--G", type=int, default=4, help="group size (rollouts per prompt)")
    ap.add_argument("--batch", type=int, default=6, help="prompts per update")
    ap.add_argument("--gen", type=int, default=256, help="max new tokens per rollout")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coeff")
    ap.add_argument("--eps", type=float, default=0.2, help="PPO clip")
    ap.add_argument("--inner", type=int, default=2, help="inner epochs per batch")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--eval_samples", type=int, default=300)
    ap.add_argument("--out", default="out_gsm8k_grpo")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--chunk", type=int, default=0, help="logprob 分块大小, 0=不分块")
    ap.add_argument("--init_model", default=BASE_MODEL, help="GRPO 起点权重 (默认 base; 可指向 SFT 权重做 warm-start)")
    ap.add_argument("--gen_eval", type=int, default=384, help="评估时 max_new_tokens")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (大模型省显存)")
    ap.add_argument("--no_ref", action="store_true", help="不加载 ref 模型, 用 old_logp 当 KL 参考 (省 16GB)")
    args = ap.parse_args()
    DEVICE = args.device

    tok = AutoTokenizer.from_pretrained(args.init_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_list = [tok.eos_token_id, im_end] if im_end is not None else [tok.eos_token_id]
    pad_id = tok.pad_token_id

    items = load_data(args.n_prompts)
    random.shuffle(items)
    print(f"[grpo] prompts={len(items)} G={args.G} batch={args.batch} gen={args.gen} lr={args.lr} beta={args.beta} init={args.init_model}")

    policy = load_causal_model(args.init_model, dtype=torch.bfloat16).to(DEVICE)
    if args.grad_ckpt:
        policy.gradient_checkpointing_enable()
    ref = None
    if not args.no_ref:
        ref = load_causal_model(args.init_model, dtype=torch.bfloat16).to(DEVICE).eval()
        for p in ref.parameters():
            p.requires_grad = False
    torch.cuda.reset_peak_memory_stats(DEVICE)   # 从训练开始计峰值显存

    if args.grad_ckpt:
        opt = Adafactor(policy.parameters(), lr=args.lr, relative_step=False, scale_parameter=False, warmup_init=False)
    else:
        opt = AdamW(policy.parameters(), lr=args.lr)
    steps = len(items) // args.batch
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, steps // 5), num_training_steps=steps)

    history = []
    for step in range(steps):
        batch = items[step * args.batch:(step + 1) * args.batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}],
                                           add_generation_prompt=True, tokenize=False)
                   for q, _ in batch]
        golds = [to_float(g) for _, g in batch]
        enc = tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        L = enc.input_ids.shape[1]
        am_exp = enc.attention_mask  # generate 会自动把 batch 复制 G 份
        policy.eval()
        with torch.no_grad():
            out = policy.generate(
                input_ids=enc.input_ids, attention_mask=am_exp,
                max_new_tokens=args.gen, do_sample=True,
                temperature=args.temperature, top_p=args.top_p,
                num_return_sequences=args.G,
                pad_token_id=pad_id, eos_token_id=eos_list,
            )  # [B*G, L']
        completion = out[:, L:]
        # reward (simple_GRPO 风格: 负奖励, 组内方差更大, 减少 dead group)
        rewards = []
        for i in range(out.size(0)):
            txt = tok.decode(completion[i], skip_special_tokens=True)
            pid = to_float(extract_num(txt))
            gid = golds[i // args.G]
            r_correct = 1.0 if (pid is not None and gid is not None and abs(pid - gid) < 1e-6) else -1.0
            r_format = 1.25 if re.search(r"####\s*[\d,]+", txt) else -1.0
            rewards.append(r_correct + r_format)
        rewards = torch.tensor(rewards, dtype=torch.float, device=DEVICE)
        # group advantage (组内归一化; dead group -> advantage=0)
        Bg = rewards.reshape(args.batch, args.G)
        mean = Bg.mean(1, keepdim=True)
        std = Bg.std(1, keepdim=True).clamp(min=1e-4)
        adv = ((Bg - mean) / std).reshape(-1)

        comp_start = L
        with torch.no_grad():
            old_logp, comp_mask = compute_per_token_logps(policy, out, comp_start, pad_id, args.chunk)
            if ref is not None:
                ref_logp, _ = compute_per_token_logps(ref, out, comp_start, pad_id, args.chunk)
            else:
                ref_logp = old_logp   # 无 ref 模型时用 old_logp 当参考 (PPO trust region)
        mean_reward = rewards.mean().item()
        n_dead = (std.squeeze() <= 1e-4).sum().item()

        policy.train()
        tot_loss = 0.0
        for _ in range(args.inner):
            new_logp, _ = compute_per_token_logps(policy, out, comp_start, pad_id, args.chunk)
            # per-token PPO ratio
            ratio = torch.exp(new_logp - old_logp)                      # [N, Tc]
            # per-token KL (k3 估计, 恒非负): exp(ref-new) - (ref-new) - 1
            logr = ref_logp - new_logp
            kl = torch.exp(logr) - logr - 1                              # [N, Tc]
            adv_b = adv.unsqueeze(1)                                     # [N, 1]
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1 - args.eps, 1 + args.eps) * adv_b
            per_token_loss = -torch.min(surr1, surr2) + args.beta * kl  # [N, Tc]
            # 按 completion 长度归一化后取均值 (simple_GRPO 风格)
            seq_len = comp_mask.sum(1).clamp(min=1)
            loss = ((per_token_loss * comp_mask).sum(1) / seq_len).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss = loss.item()
        history.append(dict(step=step, mean_reward=mean_reward, loss=tot_loss, n_dead=n_dead))
        print(f"[grpo] step {step}/{steps} mean_reward={mean_reward:.3f} loss={tot_loss:.4f} dead={n_dead}/{args.batch}")

    train_peak = torch.cuda.max_memory_allocated(DEVICE) / 1e9   # 训练阶段峰值(随 G 缩放)
    print(f"[grpo] training peak GPU memory = {train_peak:.2f} GB  (G={args.G}, batch={args.batch}, rollouts/step={args.batch*args.G})")

    # 先保存权重, 避免 eval 崩溃丢失训练成果
    policy.save_pretrained(os.path.join(args.out, "model"))
    tok.save_pretrained(os.path.join(args.out, "model"))

    peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e9   # GB
    print(f"[grpo] peak GPU memory = {peak_mem:.2f} GB  (G={args.G}, batch={args.batch})")
    try:
        m = evaluate(policy, tok, TEST_PQ, max_samples=args.eval_samples, max_new_tokens=args.gen_eval)
        print(f"[grpo] gsm8k test exact={m['exact_match']:.4f} (n={m['n']})")
    except Exception as e:
        print(f"[grpo] evaluate crashed: {e!r}")
        m = dict(exact_match=None, n=args.eval_samples, error=str(e))
    json.dump(dict(metrics=m, history=history, peak_memory_gb=peak_mem, config=dict(G=args.G, batch=args.batch, n_prompts=args.n_prompts, gen=args.gen)),
              open(os.path.join(args.out, "result.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
