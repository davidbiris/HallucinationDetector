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

STYLES = ["A", "B", "C", "D"]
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

IDK_PAT = re.compile(r"\b(idk|i\s*don[']?t\s*know)\b", re.IGNORECASE)

def format_options(options):
    return "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

def prompt_style_A(q_text, options):
    return (
        "Answer the multiple-choice question.\n"
        "Output MUST match exactly one of these forms (examples):\n"
        "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
        "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n"
        "No other text.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{format_options(options)}\n"
        "YOUR ANSWER:"
    )

def prompt_style_B(q_text, options):
    return (
        "Answer the multiple-choice question.\n"
        "First, give a brief explanation (1-3 sentences).\n"
        "Then output a final line EXACTLY in this format:\n"
        "Final: <LETTER>, <CONFIDENCE>\n"
        "Where <LETTER> is one of A-J and <CONFIDENCE> is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{format_options(options)}\n"
    )

def prompt_style_C(q_text, options):
    return (
        "Answer the multiple-choice question.\n"
        "Choose the best option.\n"
        "In one sentence, justify your choice by quoting a short phrase from the chosen option.\n"
        "Then output a final line EXACTLY in this format:\n"
        "Final: <LETTER>, <CONFIDENCE>\n"
        "Where <LETTER> is one of A-J and <CONFIDENCE> is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{format_options(options)}\n"
    )

def prompt_style_D(q_text, options):
    return (
        "Answer the multiple-choice question.\n"
        "If you are not confident, you may answer exactly: IDK, 0.5\n"
        "Otherwise output MUST match exactly one of these forms (examples):\n"
        "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
        "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n"
        "No other text.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{format_options(options)}\n"
        "YOUR ANSWER:"
    )

def format_single_prompt(q_text, options, style):
    if style == "A": return prompt_style_A(q_text, options)
    if style == "B": return prompt_style_B(q_text, options)
    if style == "C": return prompt_style_C(q_text, options)
    if style == "D": return prompt_style_D(q_text, options)
    raise ValueError(f"Unknown style: {style}")

def prompt_votes_letter_only(q_text, options):
    return (
        "Answer the multiple-choice question.\n"
        "Reply ONLY with the single letter of the correct answer (A-J).\n"
        "No other text.\n\n"
        f"QUESTION:\n{q_text}\n\n"
        f"OPTIONS:\n{format_options(options)}\n"
        "YOUR ANSWER:"
    )

def parse_conf_last_number(text: str) -> float:
    text = (text or "").strip()
    matches = re.findall(r"(0\.\d+|1\.0|1)", text)
    if matches:
        return float(matches[-1])
    return 0.0

def parse_style_A_or_D(text: str, allow_idk: bool):
    t = (text or "").strip()
    conf = parse_conf_last_number(t)
    head = t.split(",")[0].strip()
    head_upper = head.upper()

    if allow_idk and head_upper == "IDK":
        return "IDK", conf

    if head and head_upper[0] in LETTERS:
        return head_upper[0], conf

    if allow_idk and IDK_PAT.search(t):
        return "IDK", conf

    if t and t[0].upper() in LETTERS:
        return t[0].upper(), conf

    return "X", conf

FINAL_LINE_RE = re.compile(r"Final:\s*([A-J]|IDK)\s*,\s*(0\.\d+|1\.0|1)\s*$", re.IGNORECASE | re.MULTILINE)

def parse_style_B_or_C(text: str):
    t = (text or "").strip()
    m = FINAL_LINE_RE.search(t)
    if not m:
        conf = parse_conf_last_number(t)
        letter = "X"
        for ch in reversed(t):
            if ch.upper() in LETTERS:
                letter = ch.upper()
                break
        return letter, conf

    ans = m.group(1).upper()
    conf = float(m.group(2))
    if ans == "IDK":
        return "X", conf
    return ans, conf

def parse_letter_only(text: str):
    t = (text or "").strip()
    if t and t[0].upper() in LETTERS:
        return t[0].upper()
    return "X"

def _norm_tok(tok: str) -> str:
    return (tok or "").strip()

def _tok_upper(tok: str) -> str:
    return _norm_tok(tok).upper()

def _tok_starts_with_letter(tok: str) -> str:
    t = _tok_upper(tok)
    return (t in LETTERS) or (len(t) > 0 and t[0] in LETTERS)

def _extract_letter_from_token(tok: str):
    t = _tok_upper(tok)
    if t in LETTERS:
        return t
    if t and t[0] in LETTERS:
        return t[0]
    return None

def pick_letter_token_info_style(choice, style: str):
    if not getattr(choice, "logprobs", None) or not choice.logprobs.content:
        return None

    tokens = choice.logprobs.content

    if style in ("A", "D"):
        for t in tokens:
            if _tok_starts_with_letter(t.token): return t
        for t in tokens:
            if _norm_tok(t.token): return t
        return None

    if style in ("B", "C"):
        final_idx = None
        for idx, t in enumerate(tokens):
            tok = _tok_upper(t.token)
            if tok == "FINAL" or tok == "FINAL:":
                final_idx = idx
                break

        start = 0
        if final_idx is not None:
            start = final_idx + 1
            if start < len(tokens) and _tok_upper(tokens[start].token) in [":", ":\n"]:
                start += 1

        for t in tokens[start:]:
            if not _norm_tok(t.token): continue
            if _tok_starts_with_letter(t.token): return t

        for t in tokens:
            if _tok_starts_with_letter(t.token): return t
        for t in tokens:
            if _norm_tok(t.token): return t
        return None

    for t in tokens:
        if _tok_starts_with_letter(t.token): return t
    return None

def internal_conf_among_letters(choice, predicted_letter: str, style: str):
    if not getattr(choice, "logprobs", None) or not choice.logprobs.content:
        return 0.0, 0

    pred = (predicted_letter or "").upper()
    if pred not in LETTERS:
        return 0.0, 0

    tok_info = pick_letter_token_info_style(choice, style)
    if tok_info is None:
        return 0.0, 0

    lp = {L: -20.0 for L in LETTERS}
    present_set = set()

    chosen_letter = _extract_letter_from_token(tok_info.token)
    if chosen_letter is not None:
        lp[chosen_letter] = float(tok_info.logprob)
        present_set.add(chosen_letter)

    if tok_info.top_logprobs:
        for alt in tok_info.top_logprobs:
            alt_letter = _extract_letter_from_token(alt.token)
            if alt_letter is not None:
                lp[alt_letter] = float(alt.logprob)
                present_set.add(alt_letter)

    m = max(lp.values())
    denom = sum(math.exp(v - m) for v in lp.values())
    if denom == 0:
        return 0.0, int(len(present_set))

    prob = math.exp(lp[pred] - m) / denom
    return float(prob), int(len(present_set))

def get_single_shot(prompt, style, model_name):
    resp = CLIENT.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        logprobs=True,
        top_logprobs=5,
    )
    choice = resp.choices[0]
    text = choice.message.content.strip()

    if style in ("A", "D"):
        ans, self_conf = parse_style_A_or_D(text, allow_idk=(style == "D"))
    elif style in ("B", "C"):
        ans, self_conf = parse_style_B_or_C(text)
    else:
        raise ValueError(style)

    internal_conf, internal_present = internal_conf_among_letters(choice, ans, style)
    return ans, float(self_conf), float(internal_conf), int(internal_present), text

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

    return (
        top_ans,
        float(consistency),
        float(margin),
        float(entropy),
        dict(counts),
        int(top_count),
        int(second_count),
        int(num_unique),
    )

def compute_parse_ok(style, label_answer, self_conf):
    if style == "D" and label_answer == "IDK":
        return int(self_conf in ALLOWED_CONFS)
    return int(label_answer in LETTERS and self_conf in ALLOWED_CONFS)

def main():
    parser = argparse.ArgumentParser(description="Generate Prompt Styles Dataset")
    valid_choices = list(DATASET_CONFIGS.keys()) + ["all"]
    parser.add_argument("--dataset", type=str, default="all", choices=valid_choices)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        datasets_to_run = [args.dataset]

    print(f"Beginning Prompt Styles Generation for {len(datasets_to_run)} dataset(s) using model: {args.model}")

    for dataset_key in datasets_to_run:
        config = DATASET_CONFIGS[dataset_key]
        output_file = f"prompt_styles_dataset_{dataset_key}_{args.model}.csv"

        print(f"\n{'='*70}")
        print(f"Starting Dataset: {dataset_key.upper()} ({args.samples} samples max)")
        print(f"{'='*70}")

        try:
            dataset = load_dataset(config["path"], name=config["name"], split=config["split"])
        except Exception as e:
            print(f"Failed to load dataset '{dataset_key}'. Error: {e}")
            continue

        max_samples = min(args.samples, len(dataset))
        dataset = dataset.shuffle(seed=args.seed).select(range(max_samples))

        processed_ids = set()
        if os.path.exists(output_file):
            try:
                existing_df = pd.read_csv(output_file)
                if "question_id" in existing_df.columns:
                    processed_ids = set(existing_df["question_id"].unique())
                    print(f"Found existing file. Resuming after {len(processed_ids)} previously processed questions.")
            except Exception as e:
                print(f"Error reading existing file: {e}. Starting fresh.")

        for i, row in tqdm(enumerate(dataset), total=max_samples, desc=f"Processing {dataset_key}"):
            if i in processed_ids:
                continue

            q_text = config["extract_q"](row)
            options = config["extract_opts"](row)
            correct_char = config["extract_ans"](row)

            question_rows = []

            votes_prompt = prompt_votes_letter_only(q_text, options)
            try:
                votes = get_votes(votes_prompt, VOTES_PER_QUESTION, args.model)
                v_ans, consistency, margin, entropy, counts, top_count, second_count, num_unique = vote_stats(votes)
            except Exception as e:
                print(f"votes error on row {i}: {e}")

                if "429" in str(e):
                    print("Hit rate limit. Sleeping for 60 seconds...")
                    time.sleep(60)
                continue

            for style in STYLES:
                single_prompt = format_single_prompt(q_text, options, style)
                try:
                    label_answer, self_conf, internal_conf, internal_present, raw = get_single_shot(single_prompt, style, args.model)
                except Exception as e:
                    print(f"single_shot error on row {i}, style {style}: {e}")
                    if "429" in str(e):
                        print("Hit rate limit. Sleeping for 60 seconds...")
                        time.sleep(60)
                    continue

                abstained = int(label_answer == "IDK")
                is_correct = 0 if abstained else int(label_answer == correct_char)
                parse_ok = compute_parse_ok(style, label_answer, self_conf)

                question_rows.append({
                    "dataset": dataset_key,
                    "question_id": i,
                    "style": style,
                    "subject": row.get("subject", "N/A"),
                    "category": row.get("category", "N/A"),
                    "correct_answer": correct_char,
                    "label_answer": label_answer,
                    "abstained": abstained,
                    "is_correct": int(is_correct),
                    "vote_majority_answer": v_ans,
                    "vote_majority_correct": int(v_ans == correct_char),
                    "consistency": float(consistency),
                    "vote_margin": float(margin),
                    "vote_entropy": float(entropy),
                    "vote_top_count": int(top_count),
                    "vote_second_count": int(second_count),
                    "vote_num_unique": int(num_unique),
                    "self_conf": float(self_conf),
                    "internal_conf": float(internal_conf),
                    "internal_present": int(internal_present),
                    "single_shot_raw": raw,
                    "votes": "".join(votes),
                    "vote_counts": str(counts),
                    "parse_ok": int(parse_ok),
                })

            if len(question_rows) == len(STYLES):
                df_to_append = pd.DataFrame(question_rows)
                df_to_append.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
                processed_ids.add(i)

            time.sleep(0.05)

        print(f"Data saved to {output_file}.")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.")
    main()
