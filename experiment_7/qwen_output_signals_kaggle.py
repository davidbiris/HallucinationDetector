import os, re, gc, math, argparse
from collections import Counter
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LETTERS = list("ABCDEFGHIJ")
ALLOWED_CONFS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def fmt_opts(options): return "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(options))

def prompt_letter_only(q, options):
    return (f"Answer the multiple-choice question. Reply ONLY with the single letter of the correct answer (A-J).\n\n"
            f"QUESTION:\n{q}\n\nOPTIONS:\n{fmt_opts(options)}\nYOUR ANSWER:")

def prompt_style_A(q, options):
    return ("Answer the multiple-choice question.\nOutput MUST match exactly one of these forms (examples):\n"
            "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
            "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\nNo other text.\n\n"
            f"QUESTION:\n{q}\n\nOPTIONS:\n{fmt_opts(options)}\nYOUR ANSWER:")

def parse_letter(text):
    t = (text or "").strip().upper()
    return t[0] if t and t[0] in LETTERS else "X"

def parse_letter_conf(text):
    t = (text or "").strip(); m = re.findall(r"(0\.\d+|1\.0|1)", t)
    conf = float(m[-1]) if m else 0.0
    head = t.split(",")[0].strip().upper()
    return (head[0] if head and head[0] in LETTERS else "X"), conf

def vote_stats(votes):
    c = Counter(votes); top2 = c.most_common(2); top, tc = top2[0]; sc = top2[1][1] if len(top2) > 1 else 0
    K = len(votes); probs = np.array([v / K for v in c.values()])
    return {"vote_majority_answer": top, "consistency": tc / K, "vote_margin": (tc - sc) / K,
            "vote_entropy": float(max(0.0, -(probs * np.log(probs + 1e-12)).sum())),
            "vote_top_count": tc, "vote_second_count": sc, "vote_num_unique": len(c), "votes": "".join(votes)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--quantize", choices=["none", "4bit"], default="none")
    ap.add_argument("--votes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args, _ = ap.parse_known_args()

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    dev_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    if args.quantize == "4bit":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb, device_map=dev_map)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=dev_map)
    model.eval()
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in LETTERS}
    letter_ids_sp = {L: tok.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS}

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test").shuffle(seed=args.seed).select(range(args.samples))
    torch.manual_seed(args.seed)
    rows = []
    for i, row in tqdm(enumerate(ds), total=args.samples):
        q, options, correct = row["question"], row["options"], chr(65 + row["answer_index"])
        def chat(content):
            msgs = [{"role": "user", "content": content}]
            return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)

        inp = chat(prompt_letter_only(q, options))
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=1, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        logits = out.scores[0][0].float()
        probs = torch.softmax(logits, dim=-1)
        gen_id = int(out.sequences[0, -1]); label = parse_letter(tok.decode([gen_id]))
        p_first = float(probs[gen_id])
        lp = {L: max(float(probs[letter_ids[L]]), float(probs[letter_ids_sp[L]])) for L in LETTERS}
        p_letters = lp[label] / sum(lp.values()) if label in lp else 0.0
        letter_mass = float(sum(lp.values()))
        pl = np.array(list(lp.values())) / sum(lp.values()); letter_entropy = float(-(pl * np.log(pl + 1e-12)).sum())

        inp = chat(prompt_style_A(q, options))
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out.sequences[0, inp["input_ids"].shape[-1]:] if hasattr(out, "sequences") else out[0, inp["input_ids"].shape[-1]:], skip_special_tokens=True)
        conf_answer, self_conf = parse_letter_conf(text)

        inp = chat(prompt_letter_only(q, options)); votes = []
        with torch.inference_mode():
            for _ in range(args.votes):
                o = model.generate(**inp, max_new_tokens=1, do_sample=True, temperature=0.7, top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
                votes.append(parse_letter(tok.decode(o[0, -1:])))
        vs = vote_stats(votes)

        rows.append({"question_id": i, "correct_answer": correct, "label_answer": label, "is_correct": int(label == correct),
                     "logprob_first": p_first, "logprob_letters": p_letters, "letter_mass": letter_mass, "letter_entropy": letter_entropy,
                     "self_conf": self_conf, "self_conf_answer": conf_answer, "self_conf_raw": text,
                     "self_conf_answer_correct": int(conf_answer == correct),
                     "parse_ok": int(conf_answer in LETTERS and self_conf in ALLOWED_CONFS), **vs,
                     "vote_majority_correct": int(vs["vote_majority_answer"] == correct)})
        del inp, out; torch.cuda.empty_cache(); gc.collect()
        if i % 25 == 0: pd.DataFrame(rows).to_csv(f"qwen_output_signals_{args.quantize}.csv", index=False)
    pd.DataFrame(rows).to_csv(f"qwen_output_signals_{args.quantize}.csv", index=False)
    df = pd.DataFrame(rows)
    print("accuracy:", df.is_correct.mean(), "| parse_ok:", df.parse_ok.mean())
    from sklearn.metrics import roc_auc_score
    for f in ["logprob_first", "logprob_letters", "self_conf", "consistency", "vote_margin"]:
        print(f"AUROC {f}: {roc_auc_score(df.is_correct, df[f]):.3f}")

if __name__ == "__main__":
    main()
