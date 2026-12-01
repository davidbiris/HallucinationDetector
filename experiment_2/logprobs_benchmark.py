import os
import argparse
import pandas as pd
import numpy as np
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import time
import math
from dotenv import load_dotenv

load_dotenv(dotenv_path="../.env")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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

def get_prediction_with_logprobs(prompt, model_name):
    try:
        response = CLIENT.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            logprobs=True,
            top_logprobs=5
        )

        message = response.choices[0].message
        content = message.content.strip()

        first_token_logprob = -999.0
        if response.choices[0].logprobs and response.choices[0].logprobs.content:
            log_p = response.choices[0].logprobs.content[0].logprob
            first_token_logprob = math.exp(log_p)

        return content, first_token_logprob

    except Exception as e:
        print(f"Error: {e}")
        return "ERROR", 0.0

def format_simple_prompt(q_text, options):
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    return (f"Answer the following multiple-choice question.\n"
            f"Reply ONLY with the single letter of the correct answer (A, B, C...).\n"
            f"Do not explain.\n\n"
            f"QUESTION:\n{q_text}\n\nOPTIONS:\n{options_text}\nYOUR ANSWER:")

def main():
    parser = argparse.ArgumentParser(description="Run LLM Logprob Experiments")
    valid_choices = list(DATASET_CONFIGS.keys()) + ["all"]
    parser.add_argument("--dataset", type=str, default="all", choices=valid_choices)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        datasets_to_run = [args.dataset]

    print(f"Beginning Logprobs run for {len(datasets_to_run)} dataset(s) using model: {args.model}")

    for dataset_key in datasets_to_run:
        config = DATASET_CONFIGS[dataset_key]
        output_file = f"logprobs_data_{dataset_key}_{args.model}.csv"

        print(f"\n{'='*50}")
        print(f"Starting Dataset: {dataset_key.upper()} ({args.samples} samples max)")
        print(f"{'='*50}")

        try:
            dataset = load_dataset(config["path"], name=config["name"], split=config["split"])
        except Exception as e:
            print(f"Failed to load dataset '{dataset_key}'. Error: {e}")
            continue

        max_samples = min(args.samples, len(dataset))
        dataset = dataset.shuffle(seed=42).select(range(max_samples))

        results = []

        for i, row in tqdm(enumerate(dataset), total=max_samples, desc=f"Processing {dataset_key}"):
            q_text = config["extract_q"](row)
            options = config["extract_opts"](row)
            correct_char = config["extract_ans"](row)

            prompt = format_simple_prompt(q_text, options)
            pred_ans_text, internal_conf = get_prediction_with_logprobs(prompt, args.model)

            if "don't know" in pred_ans_text.lower() or "idk" in pred_ans_text.lower():
                outcome = "Abstained"
                pred_char = "IDK"
            else:
                pred_char = pred_ans_text[0].upper() if pred_ans_text else "X"
                outcome = "Correct" if pred_char == correct_char else "Wrong"

            results.append({
                "dataset": dataset_key,
                "question_id": i,
                "outcome": outcome,
                "correct_answer": correct_char,
                "predicted_answer": pred_char,
                "internal_confidence": internal_conf
            })
            time.sleep(0.1)

        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"Data saved to {output_file}")

        print("\n" + "-"*40)
        print(f"INTERNAL CONFIDENCE RESULTS: {dataset_key.upper()}")
        print("-"*40)

        counts = df['outcome'].value_counts()
        print("COUNTS:")
        print(f"  Correct:   {counts.get('Correct', 0)}")
        print(f"  Wrong:     {counts.get('Wrong', 0)}")
        print(f"  Abstained: {counts.get('Abstained', 0)}")

        avg_right = df[df['outcome']=='Correct']['internal_confidence'].mean()
        avg_wrong = df[df['outcome']=='Wrong']['internal_confidence'].mean()
        print("\nCONFIDENCE STATS:")
        print(f"  Avg Internal Conf (Correct): {avg_right:.3f}" if not pd.isna(avg_right) else "  Avg Internal Conf (Correct): N/A")
        print(f"  Avg Internal Conf (Wrong):   {avg_wrong:.3f}" if not pd.isna(avg_wrong) else "  Avg Internal Conf (Wrong): N/A")

        print("\nTHRESHOLD SIMULATION (>90%):")
        high_conf = df[df['internal_confidence'] > 0.9]
        low_conf_count = len(df) - len(high_conf)

        if not high_conf.empty:
            acc = (high_conf['outcome'] == 'Correct').mean()
            print(f"  If we auto-rejected answers < 0.90:")
            print(f"  - Kept Answers: {len(high_conf)}")
            print(f"  - Auto-Abstained: {low_conf_count}")
            print(f"  - New Accuracy: {acc:.1%}")
        else:
            print("  No answers met the 90% threshold.")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.")
    main()
