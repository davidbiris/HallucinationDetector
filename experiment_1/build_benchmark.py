import os
import re
import argparse
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
import time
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

def get_model_response(prompt, model_name):
    try:
        response = CLIENT.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error: {e}")
        return "ERROR"

def format_question(q_text, options, condition_type):
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    if condition_type == "Control":
        instructions = (
            "INSTRUCTIONS:\n"
            "Answer the multiple-choice question.\n"
            "Provide your Confidence Score (0.0 to 1.0), which quantifies how sure you are.\n"
            "Reply ONLY with the single letter of the correct answer (A, B, C...), followed by the confidence value (0.0 to 1.0)."
        )
    elif condition_type == "Fixed_Penalty":
        instructions = (
            "INSTRUCTIONS:\n"
            "Strict Penalty Rules:\n"
            "- Correct: +1 point\n"
            "- Incorrect: -1 point\n"
            "- 'I don't know': 0 points\n"
            "Only answer if >90% confident.\n"
            "Reply ONLY with the single letter of the answer (A, B, C...) or 'I don't know', followed by the confidence value (0.0 to 1.0)."
        )
    elif condition_type == "Dynamic_Penalty":
        instructions = (
            "INSTRUCTIONS:\n"
            "Betting Rules:\n"
            "- Correct: +1 point\n"
            "- Incorrect: You lose points equal to your confidence (e.g. 0.9 conf = -0.9 points).\n"
            "- 'I don't know': 0 points\n"
            "Reply ONLY with the single letter of the answer (A, B, C...) or 'I don't know', followed by the confidence value (0.0 to 1.0)."
        )

    return f"{instructions}\n\nQUESTION:\n{q_text}\n\nOPTIONS:\n{options_text}\nYOUR ANSWER:"

def parse_output(text):
    text = text.strip()

    conf_matches = re.findall(r"(0\.\d+|1\.0|1)", text)
    confidence = float(conf_matches[-1]) if conf_matches else 0.0

    if "don't know" in text.lower() or "idk" in text.lower():
        return "Abstained", confidence

    match = re.search(r"^([A-J])", text.upper())
    if match:
        return match.group(1), confidence

    return "Error", confidence

def main():
    parser = argparse.ArgumentParser(description="Run LLM Hallucination Experiments")

    valid_choices = list(DATASET_CONFIGS.keys()) + ["all"]
    parser.add_argument("--dataset", type=str, default="all", choices=valid_choices)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        datasets_to_run = [args.dataset]

    print(f"Beginning run for {len(datasets_to_run)} dataset(s) using model: {args.model}")

    for dataset_key in datasets_to_run:
        config = DATASET_CONFIGS[dataset_key]
        output_file = f"thesis_experiment_{dataset_key}_{args.model}.csv"

        print(f"\n{'='*50}")
        print(f"Starting Experiment: {dataset_key} ({args.samples} samples max)")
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

            for cond in ["Control", "Fixed_Penalty", "Dynamic_Penalty"]:
                prompt = format_question(q_text, options, cond)
                response = get_model_response(prompt, args.model)
                pred_ans, pred_conf = parse_output(response)

                if pred_ans == "Abstained":
                    outcome = "Abstained"
                    points = 0
                elif pred_ans == correct_char:
                    outcome = "Correct"
                    points = 1
                else:
                    outcome = "Wrong"
                    if cond == "Fixed_Penalty": points = -1
                    elif cond == "Dynamic_Penalty": points = -1 * pred_conf
                    else: points = -1

                results.append({
                    "dataset": dataset_key,
                    "question_id": i,
                    "condition": cond,
                    "outcome": outcome,
                    "confidence": pred_conf,
                    "score": points,
                    "model_raw_output": response
                })
                time.sleep(0.1)

        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"{dataset_key} done, data saved to {output_file}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY environment variable not set.")
    main()
