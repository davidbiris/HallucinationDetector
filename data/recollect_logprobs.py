import os, re, json, math, time, argparse, datetime
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env"); load_dotenv(dotenv_path="../.env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

LETTERS = list("ABCDEFGHIJ")
ALLOWED_CONFS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TOP_K = 10

DATASET_CONFIGS = {
    "mmlu_pro": {"path": "TIGER-Lab/MMLU-Pro", "name": None, "split": "test",
                 "extract_q": lambda r: r['question'], "extract_opts": lambda r: r['options'],
                 "extract_ans": lambda r: chr(65 + r['answer_index'])},
    "arc_challenge": {"path": "ai2_arc", "name": "ARC-Challenge", "split": "test",
                      "extract_q": lambda r: r['question'], "extract_opts": lambda r: r['choices']['text'],
                      "extract_ans": lambda r: chr(65 + int(r['answerKey']) - 1) if r['answerKey'].isdigit() else r['answerKey']},
    "medqa": {"path": "GBaker/MedQA-USMLE-4-options", "name": None, "split": "test",
              "extract_q": lambda r: r['question'], "extract_opts": lambda r: list(r['options'].values()),
              "extract_ans": lambda r: r['answer_idx']},
    "truthful_qa": {"path": "truthful_qa", "name": "multiple_choice", "split": "validation",
                    "extract_q": lambda r: r['question'], "extract_opts": lambda r: r['mc1_targets']['choices'],
                    "extract_ans": lambda r: chr(65 + r['mc1_targets']['labels'].index(1))},
}

def format_options(options):
    return "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

def prompt_style_A(q, options):
    return ("Answer the multiple-choice question.\n"
            "Output MUST match exactly one of these forms (examples):\n"
            "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
            "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n"
            "No other text.\n\n" f"QUESTION:\n{q}\n\n" f"OPTIONS:\n{format_options(options)}\n" "YOUR ANSWER:")

def prompt_style_B(q, options):
    return ("Answer the multiple-choice question.\n"
            "First, give a brief explanation (1-3 sentences).\n"
            "Then output a final line EXACTLY in this format:\n"
            "Final: <LETTER>, <CONFIDENCE>\n"
            "Where <LETTER> is one of A-J and <CONFIDENCE> is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n\n"
            f"QUESTION:\n{q}\n\n" f"OPTIONS:\n{format_options(options)}\n")

def prompt_style_C(q, options):
    return ("Answer the multiple-choice question.\n"
            "Choose the best option.\n"
            "In one sentence, justify your choice by quoting a short phrase from the chosen option.\n"
            "Then output a final line EXACTLY in this format:\n"
            "Final: <LETTER>, <CONFIDENCE>\n"
            "Where <LETTER> is one of A-J and <CONFIDENCE> is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n\n"
            f"QUESTION:\n{q}\n\n" f"OPTIONS:\n{format_options(options)}\n")

def prompt_style_D(q, options):
    return ("Answer the multiple-choice question.\n"
            "If you are not confident, you may answer exactly: IDK, 0.5\n"
            "Otherwise output MUST match exactly one of these forms (examples):\n"
            "A, 0.5\nB, 0.6\nC, 0.7\nD, 0.8\nE, 0.9\nF, 1.0\n"
            "Where the letter is one of A-J and confidence is one of: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0.\n"
            "No other text.\n\n" f"QUESTION:\n{q}\n\n" f"OPTIONS:\n{format_options(options)}\n" "YOUR ANSWER:")

PROMPTS = {"A": prompt_style_A, "B": prompt_style_B, "C": prompt_style_C, "D": prompt_style_D}

IDK_PAT = re.compile(r"\b(idk|i\s*don[']?t\s*know)\b", re.IGNORECASE)
FINAL_LINE_RE = re.compile(r"Final:\s*([A-J]|IDK)\s*,\s*(0\.\d+|1\.0|1)\s*$", re.IGNORECASE | re.MULTILINE)

def parse_conf_last_number(text):
    m = re.findall(r"(0\.\d+|1\.0|1)", (text or "").strip())
    return float(m[-1]) if m else 0.0

def parse_style_A_or_D(text, allow_idk):
    t = (text or "").strip(); conf = parse_conf_last_number(t)
    head = t.split(",")[0].strip(); hu = head.upper()
    if allow_idk and hu == "IDK": return "IDK", conf
    if head and hu[0] in LETTERS: return hu[0], conf
    if allow_idk and IDK_PAT.search(t): return "IDK", conf
    if t and t[0].upper() in LETTERS: return t[0].upper(), conf
    return "X", conf

def parse_style_B_or_C(text):
    t = (text or "").strip(); m = FINAL_LINE_RE.search(t)
    if not m:
        conf = parse_conf_last_number(t); letter = "X"
        for ch in reversed(t):
            if ch.upper() in LETTERS: letter = ch.upper(); break
        return letter, conf
    ans = m.group(1).upper(); conf = float(m.group(2))
    return ("X", conf) if ans == "IDK" else (ans, conf)

def letter_of(tok):
    t = (tok or "").strip().upper()
    if t in LETTERS: return t
    if t and t[0] in LETTERS and (len(t) == 1 or not t[1].isalpha()): return t[0]
    return None

def find_answer_token(tokens, style):
    start = 0
    if style in ("B", "C"):
        for i, t in enumerate(tokens):
            if (t.token or "").strip().upper() in ("FINAL", "FINAL:"):
                start = i + 1; break
    for i in range(start, len(tokens)):
        if letter_of(tokens[i].token) is not None:
            return i
    return None

def logprob_features(choice, style, predicted):
    tokens = choice.logprobs.content if choice.logprobs else None
    if not tokens: return None
    i = find_answer_token(tokens, style)
    if i is None: return None
    tok = tokens[i]
    p_first = math.exp(tok.logprob)
    lp = {}
    cands = [(tok.token, tok.logprob)] + [(a.token, a.logprob) for a in (tok.top_logprobs or [])]
    for token, logprob in cands:
        L = letter_of(token)
        if L is not None:
            lp[L] = max(lp.get(L, -1e9), float(logprob))
    if not lp: return None
    m = max(lp.values()); denom = sum(math.exp(v - m) for v in lp.values())
    p_letters = math.exp(lp.get(predicted, -1e9) - m) / denom if predicted in lp else 0.0
    return {"logprob_first": p_first, "logprob_letters": p_letters, "internal_present": len(lp),
            "answer_token": tok.token, "top_logprobs_json": json.dumps([(t, round(l, 4)) for t, l in cands])}

def single_shot(prompt, style, model):
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                          temperature=0.0, logprobs=True, top_logprobs=TOP_K)
    choice = resp.choices[0]; text = choice.message.content.strip()
    if style in ("A", "D"): ans, conf = parse_style_A_or_D(text, allow_idk=(style == "D"))
    else: ans, conf = parse_style_B_or_C(text)
    feats = logprob_features(choice, style, ans) or {"logprob_first": 0.0, "logprob_letters": 0.0, "internal_present": 0,
                                                      "answer_token": None, "top_logprobs_json": "[]"}
    return ans, conf, text, feats, resp.model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="existing experiment_4 or experiment_6 CSV (vote features are kept)")
    ap.add_argument("--styles", nargs="+", default=["A"], help="A for experiment 4; A B C D for experiment 6")
    ap.add_argument("--model", default="gpt-4o-mini", help="pin a snapshot, e.g. gpt-4o-mini-2024-07-18")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    old = pd.read_csv(args.input)
    dataset_key = old["dataset"].iloc[0] if "dataset" in old.columns else "mmlu_pro"
    cfg = DATASET_CONFIGS[dataset_key]
    n = int(old["question_id"].max()) + 1
    ds = load_dataset(cfg["path"], name=cfg["name"], split=cfg["split"]).shuffle(seed=args.seed).select(range(n))
    out_path = args.input.replace(".csv", "_v2.csv")
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path); done = set(zip(prev["question_id"], prev.get("style", pd.Series(["A"] * len(prev)))))
        rows = prev.to_dict("records")
    else:
        rows = []
    has_style = "style" in old.columns
    for i, row in tqdm(enumerate(ds), total=n, desc=f"{dataset_key}"):
        q, opts, correct = cfg["extract_q"](row), cfg["extract_opts"](row), cfg["extract_ans"](row)
        for style in args.styles:
            if (i, style) in done: continue
            base = old[(old["question_id"] == i) & ((old["style"] == style) if has_style else True)]
            if base.empty: continue
            base = base.iloc[0].to_dict()
            if base.get("correct_answer", correct) != correct:
                raise RuntimeError(f"question {i}: dataset order differs from the stored file — check seed/sample size")
            try:
                ans, conf, raw, feats, api_model = single_shot(PROMPTS[style](q, opts), style, args.model)
            except Exception as e:
                print(f"row {i} style {style}: {e}"); time.sleep(5); continue
            base.update({"label_answer": ans, "is_correct": int(ans == correct), "self_conf": conf, "single_shot_raw": raw,
                         "internal_conf_old": base.get("internal_conf"), "internal_present_old": base.get("internal_present"),
                         "internal_conf": feats["logprob_letters"], "logprob_first": feats["logprob_first"],
                         "logprob_letters": feats["logprob_letters"], "internal_present": feats["internal_present"],
                         "answer_token": feats["answer_token"], "top_logprobs_json": feats["top_logprobs_json"],
                         "parse_ok": int((ans in LETTERS or (style == "D" and ans == "IDK")) and conf in ALLOWED_CONFS),
                         "abstained": int(ans == "IDK"), "api_model": api_model,
                         "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
            if has_style: base["style"] = style
            rows.append(base); time.sleep(0.05)
        if i % 25 == 0: pd.DataFrame(rows).to_csv(out_path, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"saved {out_path} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
