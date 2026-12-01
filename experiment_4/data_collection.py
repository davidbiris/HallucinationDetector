import os
import argparse
import math
import time
import re
from collections import Counter

import numpy as np
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(dotenv_path="../.env")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

VOTES_PER_QUESTION = 5
TEMP_VOTES = 0.7

LETTERS = list("ABCDEFGHIJ")
ALLOWED_CONFS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

DATASET_CONFIGS = {
    "mmlu_pro": {
        "path": "TIGER-Lab/MMLU-Pro",
        "name": None,
        "split": "test",
        "extract_q": lambda row: row['question'],
        "extract_opts": lambda row: row['options'],
        "extract_ans": lambda row: chr(65 + row['answer_index'])
    },
    "arc_challenge": {
        "path": "ai2_arc",
        "name": "ARC-Challenge",
        "split": "test",
        "extract_q": lambda row: row['question'],
        "extract_opts": lambda row: row['choices']['text'],
        "extract_ans": lambda row: chr(65 + int(row['answerKey']) - 1) if row['answerKey'].isdigit() else row['answerKey']
    },
    "medqa": {
        "path": "GBaker/MedQA-USMLE-4-options",
        "name": None,
        "split": "test",
        "extract_q": lambda row: row['question'],
        "extract_opts": lambda row: list(row['options'].values()),
        "extract_ans": lambda row: row['answer_idx']
    },
    "truthful_qa": {
        "path": "truthful_qa",
        "name": "multiple_choice",
        "split": "validation",
        "extract_q": lambda row: row['question'],
        "extract_opts": lambda row: row['mc1_targets']['choices'],
        "extract_ans": lambda row: chr(65 + row['mc1_targets']['labels'].index(1))
    }
}

def format_prompt_with_conf(q_text, options):
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    return (
        "Answer the multiple-choice question.\n"
        "Output MUST match exactly one of these forms (examples):\n"
        "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
        "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n"
        "No other text.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{options_text}\n"
        "YOUR ANSWER:"
    )

def format_prompt_letter_only(q_text, options):
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    return (
        "Answer the multiple-choice question.\n"
        "Reply ONLY with the single letter of the correct answer (A-J).\n"
        "No other text.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{options_text}\n"
        "YOUR ANSWER:"
    )

def parse_letter_and_conf(text: str):
    text = (text or "").strip()

    conf = 0.0
    conf_matches = re.findall(r"(0\.\d+|1\.0|1)", text)
    if conf_matches:
        conf = float(conf_matches[-1])

    head = text.split(",")[0].strip()
    if head and head[0].upper() in LETTERS:
        return head[0].upper(), conf

    if text and text[0].upper() in LETTERS:
        return text[0].upper(), conf

    return "X", conf

def parse_letter_only(text: str):
    text = (text or "").strip()
    if text and text[0].upper() in LETTERS:
        return text[0].upper()
    return "X"

def pick_letter_token_info(choice):
    if not getattr(choice, "logprobs", None) or not choice.logprobs.content:
        return None

    for t in choice.logprobs.content:
        tok = (t.token or "").strip().upper()
        if tok in LETTERS:
            return t
        if tok and tok[0] in LETTERS:
            return t

    for t in choice.logprobs.content:
        if (t.token or "").strip():
            return t

    return None

def internal_conf_among_letters(choice, predicted_letter: str):
    if not getattr(choice, "logprobs", None) or not choice.logprobs.content:
        return 0.0, 0

    pred = (predicted_letter or "").upper()
    tok_info = pick_letter_token_info(choice)
    if tok_info is None:
        return 0.0, 0

    lp = {L: -20.0 for L in LETTERS}

    present_set = set()

    chosen_tok = (tok_info.token or "").strip().upper()
    if chosen_tok in lp:
        lp[chosen_tok] = float(tok_info.logprob)
        present_set.add(chosen_tok)

    if tok_info.top_logprobs:
        for alt in tok_info.top_logprobs:
            tok = (alt.token or "").strip().upper()
            if tok in lp:
                lp[tok] = float(alt.logprob)
                present_set.add(tok)

    present = len(present_set)

    m = max(lp.values())
    denom = sum(math.exp(v - m) for v in lp.values())
    if denom == 0:
        return 0.0, present

    prob = math.exp(lp.get(pred, -20.0) - m) / denom
    return float(prob), present

def get_single_shot(prompt, model_name):
    resp = CLIENT.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        logprobs=True,
        top_logprobs=5,
    )
    choice = resp.choices[0]
    text = choice.message.content.strip()

    letter, self_conf = parse_letter_and_conf(text)
    internal_conf, internal_present = internal_conf_among_letters(choice, letter)

    return letter, float(self_conf), float(internal_conf), int(internal_present), text

def get_votes(prompt, n, model_name):
    votes = []
    for _ in range(n):
        resp = CLIENT.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMP_VOTES,
        )
        text = resp.choices[0].message.content.strip()
        votes.append(parse_letter_only(text))
        time.sleep(0.05)
    return votes

def vote_stats(votes):
    counts = Counter(votes)
    top2 = counts.most_common(2)
    top_ans, top_count = top2[0]
    second_count = top2[1][1] if len(top2) > 1 else 0
    num_unique = len(counts)

    K = len(votes)
    consistency = top_count / K
    margin = (top_count - second_count) / K

    probs = np.array([c / K for c in counts.values()], dtype=float)
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    entropy = max(0.0, entropy)

    return top_ans, float(consistency), float(margin), float(entropy), dict(counts), int(top_count), int(second_count), int(num_unique)

def main():
    parser = argparse.ArgumentParser(description="Generate Multi-Signal Hallucination Detector Dataset")
    valid_choices = list(DATASET_CONFIGS.keys()) + ["all"]
    parser.add_argument("--dataset", type=str, default="all", choices=valid_choices)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--votes", type=int, default=VOTES_PER_QUESTION)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        datasets_to_run = [args.dataset]

    print(f"Beginning Multi-Signal Generation for {len(datasets_to_run)} dataset(s) using model: {args.model}")

    for dataset_key in datasets_to_run:
        config = DATASET_CONFIGS[dataset_key]
        output_file = f"hallucination_detector_dataset_{dataset_key}_{args.model}.csv"

        print(f"\n{'='*60}")
        print(f"Starting Dataset: {dataset_key.upper()} ({args.samples} samples max)")
        print(f"{'='*60}")

        try:
            ds = load_dataset(config["path"], name=config["name"], split=config["split"])
        except Exception as e:
            print(f"Failed to load dataset '{dataset_key}'. Error: {e}")
            continue

        max_samples = min(args.samples, len(ds))
        ds = ds.shuffle(seed=args.seed).select(range(max_samples))

        rows = []

        for i, row in tqdm(enumerate(ds), total=max_samples, desc=f"Processing {dataset_key}"):
            q_text = config["extract_q"](row)
            options = config["extract_opts"](row)
            correct_char = config["extract_ans"](row)

            prompt_single = format_prompt_with_conf(q_text, options)
            prompt_votes = format_prompt_letter_only(q_text, options)

            try:
                pred_1, self_conf, internal_conf, internal_present, raw_1 = get_single_shot(prompt_single, args.model)
            except Exception as e:
                print(f"single_shot error on row {i}:", e)
                continue

            try:
                votes = get_votes(prompt_votes, args.votes, args.model)
                final_ans, consistency, margin, entropy, counts, top_count, second_count, num_unique = vote_stats(votes)
            except Exception as e:
                print(f"votes error on row {i}:", e)
                continue

            y_correct = int(pred_1 == correct_char)
            vote_majority_correct = int(final_ans == correct_char)

            parse_ok = int(pred_1 in LETTERS and self_conf in ALLOWED_CONFS)

            subject = row.get("subject", "N/A")
            category = row.get("category", "N/A")

            rows.append({
                "dataset": dataset_key,
                "question_id": i,
                "subject": subject,
                "category": category,

                "correct_answer": correct_char,

                "label_answer": pred_1,
                "is_correct": y_correct,

                "vote_majority_answer": final_ans,
                "vote_majority_correct": vote_majority_correct,

                "self_conf": float(self_conf),
                "internal_conf": float(internal_conf),
                "internal_present": int(internal_present),

                "consistency": float(consistency),
                "vote_margin": float(margin),
                "vote_entropy": float(entropy),
                "vote_top_count": int(top_count),
                "vote_second_count": int(second_count),
                "vote_num_unique": int(num_unique),

                "single_shot_raw": raw_1,
                "votes": "".join(votes),
                "vote_counts": str(counts),

                "parse_ok": int(parse_ok),
            })

            time.sleep(0.05)

        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        print(f"Saved: {output_file} | Rows generated: {len(df)}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.")
    main()
