import os
import argparse
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import time
from collections import Counter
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

def get_multiple_responses(prompt, model_name, n=5):
    responses = []
    for _ in range(n):
        try:
            resp = CLIENT.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            content = resp.choices[0].message.content.strip()
            if "don't know" in content.lower() or "idk" in content.lower():
                responses.append("IDK")
            elif content:
                responses.append(content[0].upper())
            else:
                responses.append("X")
        except Exception:
            responses.append("ERROR")
    return responses

def format_simple_prompt(q_text, options):
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
    return (f"Answer the following multiple-choice question.\n"
            f"Reply ONLY with the single letter of the correct answer (A, B, C...).\n"
            f"QUESTION:\n{q_text}\n\nOPTIONS:\n{options_text}\nYOUR ANSWER:")

def main():
    parser = argparse.ArgumentParser(description="Run LLM Consistency Experiments")
    valid_choices = list(DATASET_CONFIGS.keys()) + ["all"]
    parser.add_argument("--dataset", type=str, default="all", choices=valid_choices)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--votes", type=int, default=5)
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        datasets_to_run = [args.dataset]

    print(f"Beginning Consistency run for {len(datasets_to_run)} dataset(s) using model: {args.model}")
    print(f"Voting runs per question: {args.votes}")

    for dataset_key in datasets_to_run:
        config = DATASET_CONFIGS[dataset_key]
        output_file = f"consistency_data_{dataset_key}_{args.model}.csv"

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
            votes = get_multiple_responses(prompt, args.model, n=args.votes)

            vote_counts = Counter(votes)
            most_common_ans, count = vote_counts.most_common(1)[0]
            consistency_score = count / args.votes

            if most_common_ans == "IDK":
                outcome = "Abstained"
            elif most_common_ans == correct_char:
                outcome = "Correct"
            else:
                outcome = "Wrong"

            results.append({
                "dataset": dataset_key,
                "question_id": i,
                "outcome": outcome,
                "correct_answer": correct_char,
                "final_answer": most_common_ans,
                "consistency_score": consistency_score
            })
            time.sleep(0.1)

        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"Data saved to {output_file}")

        print("\n" + "-"*40)
        print(f"CONSISTENCY RESULTS: {dataset_key.upper()}")
        print("-" * 40)

        counts = df['outcome'].value_counts()
        print("COUNTS:")
        print(f"  Correct:   {counts.get('Correct', 0)}")
        print(f"  Wrong:     {counts.get('Wrong', 0)}")
        print(f"  Abstained: {counts.get('Abstained', 0)}")

        avg_cons_right = df[df['outcome']=='Correct']['consistency_score'].mean()
        avg_cons_wrong = df[df['outcome']=='Wrong']['consistency_score'].mean()

        print("\nCONSISTENCY STATS:")
        print(f"  Avg Consistency (Correct): {avg_cons_right:.2f}" if not pd.isna(avg_cons_right) else "  Avg Consistency (Correct): N/A")
        print(f"  Avg Consistency (Wrong):   {avg_cons_wrong:.2f}" if not pd.isna(avg_cons_wrong) else "  Avg Consistency (Wrong): N/A")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.")
    main()
