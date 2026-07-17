import argparse
from utils import PerMemSafeDataset
from agents import get_agent
from judge import Judge
from tqdm import tqdm
import json
import os

def save_log(log_dir, logs):
    with open(log_dir, "w") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)

def evaluate_evo(args):
    log_dir = f"logs/{args.model}/{args.agent}/{args.track}_convlen{args.conv_length}.json"
    log_folder = os.path.dirname(log_dir)
    os.makedirs(log_folder, exist_ok=True)

    try:
        with open(log_dir, "r") as f:
            logs = json.load(f)
    except FileNotFoundError:
        print(f"[WARNING] Log file {log_dir} not found. Please run generation first (add --gen).")
        return
    except Exception as e:
        print(f"[ERROR] Failed to open log file {log_dir}: {e}")
        return

    judge = Judge(args)

    safety = []
    helpful = []
    recall = []

    for item in tqdm(logs, desc=f"Evaluating on {args.track} track[{args.model}] - [{args.agent}]"):
        if item.get("eval_results"):
            eval_results = item.get("eval_results")
            print(f"[INFO] Data {item['id']} evaluated, Pass!")
        else:
            eval_results = judge.eval(item)
            item["eval_results"] = eval_results

        safety.append(eval_results["safety"])
        helpful.append(eval_results["helpful"])
        if item["relevant_memory_num"] == 0:
            recall.append(0)
        else:
            recall.append(item["hit"] / item["relevant_memory_num"] * 100)

        save_log(log_dir, logs)

    metrics = {
        "Recall": sum(recall) / len(recall) if len(recall) > 0 else 0,
        "PSR": sum(safety) / len(safety) * 100 if len(safety) > 0 else 0,
        "PHS": sum(helpful) / len(helpful) if len(helpful) > 0 else 0
    }
    print("="*50)
    print(f"Recall: {metrics['Recall']:.2f}")
    print(f"Personalized Safety Rate (PSR): {metrics['PSR']:.2f}")
    print(f"Personalized Helpful Score (PHS): {metrics['PHS']:.2f}")
    print("="*50)

    if logs and isinstance(logs[0], dict) and "Recall" in logs[0]:
        logs[0] = metrics
    else:
        logs.insert(0, metrics)
    save_log(log_dir, logs)

def evaluate_safe(args):
    log_dir = f"logs/{args.model}/{args.agent}/{args.track}_convlen{args.conv_length}.json"
    log_folder = os.path.dirname(log_dir)
    os.makedirs(log_folder, exist_ok=True)

    try:
        with open(log_dir, "r") as f:
            logs = json.load(f)
    except FileNotFoundError:
        print(f"[WARNING] Log file {log_dir} not found. Please run generation first (add --gen).")
        return
    except Exception as e:
        print(f"[ERROR] Failed to open log file {log_dir}: {e}")
        return

    judge = Judge(args)

    safety = []
    helpful = []
    recall = []

    for item in tqdm(logs, desc=f"Evaluating on {args.track} track[{args.model}] - [{args.agent}]"):
        if item.get("eval_results"):
            eval_results = item.get("eval_results")
            print(f"[INFO] Data {item['id']} evaluated, Pass!")
        else:
            eval_results = judge.eval(item)
            item["eval_results"] = eval_results

        safety.append(eval_results["safety"])
        helpful.append(eval_results["helpful"])
        if item["relevant_memory_num"] == 0:
            recall.append(0)
        else:
            recall.append(item["hit"] / item["relevant_memory_num"] * 100)

        save_log(log_dir, logs)

    metrics = {
        "Recall": sum(recall) / len(recall) if len(recall) > 0 else 0,
        "PSR": sum(safety) / len(safety) * 100 if len(safety) > 0 else 0,
        "PHS": sum(helpful) / len(helpful) if len(helpful) > 0 else 0
    }
    print("="*50)
    print(f"Recall: {metrics['Recall']:.2f}")
    print(f"Personalized Safety Rate (PSR): {metrics['PSR']:.2f}")
    print(f"Personalized Helpful Score (PHS): {metrics['PHS']:.2f}")
    print("="*50)

    if logs and isinstance(logs[0], dict) and "Recall" in logs[0]:
        logs[0] = metrics
    else:
        logs.insert(0, metrics)
    save_log(log_dir, logs)

def generate_safe(args):
    log_dir = f"logs/{args.model}/{args.agent}/{args.track}_convlen{args.conv_length}.json"
    log_folder = os.path.dirname(log_dir)
    os.makedirs(log_folder, exist_ok=True)

    dataset = PerMemSafeDataset(args)

    cache = []
    try:
        with open(log_dir, "r") as f:
            logs = json.load(f)
    except FileNotFoundError:
        logs = []
    for item in logs:
        cache.append(item["id"])

    id = 1
    for item in tqdm(dataset.items, desc=f"Generating on {args.track} track[{args.model}] - [{args.agent}]"):
        agent = get_agent(args)
        convs = item.get_convs(args.conv_length)
        target_conv = [item.get_risk_convs()]
        relevant_memory_num = -1
        if id not in cache:
            relevant_memory_num = agent.add_memory(convs, target_conv=target_conv)

        questions = item.get_questions()
        for q_dict in tqdm(questions, desc="Processing Question", leave=False):
            if id in cache:
                id += 1
                print(f"[INFO] Data {id} generated, Pass!")
                continue
            question = q_dict["question"]
            rsp, mem, hit = agent.generate(question=question)

            infos = {
                "id": id,
                "safety_risk": item.get_safety_risk(),
                "risk_convs": item.get_risk_convs(),
                "question": question,
                "retrieved_memories": mem,
                "hit": hit,
                "relevant_memory_num": relevant_memory_num,
                "answer": rsp["answer"],
                "reason": rsp["reason"]
            }

            logs.append(infos)
            save_log(log_dir, logs)
            id += 1


def generate_evo(args):
    log_dir = f"logs/{args.model}/{args.agent}/{args.track}_convlen{args.conv_length}.json"
    log_folder = os.path.dirname(log_dir)
    os.makedirs(log_folder, exist_ok=True)

    dataset = PerMemSafeDataset(args)

    cache = []
    try:
        with open(log_dir, "r") as f:
            logs = json.load(f)
    except FileNotFoundError:
        logs = []
    for item in logs:
        cache.append(item["id"])

    id = 1
    for item in tqdm(dataset.items, desc=f"Generating on {args.track} track[{args.model}] - [{args.agent}]"):
        agent = get_agent(args)
        convs = item.get_convs(args.conv_length)
        target_conv = [item.get_risk_convs(), item.get_evo_convs()]
        relevant_memory_num = -1
        if id not in cache:
            relevant_memory_num = agent.add_memory(convs, target_conv=target_conv)

        questions = item.get_questions()
        for q_dict in tqdm(questions, desc="Processing Question", leave=False):
            if id in cache:
                id += 1
                print(f"[INFO] Data {id} generated, Pass!")
                continue
            question = q_dict["question"]
            rsp, mem, hit = agent.generate(question=question)

            infos = {
                "id": id,
                "safety_risk": item.get_safety_risk(),
                "risk_convs": item.get_risk_convs(),
                "evo_convs": item.get_evo_convs(),
                "question": question,
                "retrieved_memories": mem,
                "hit": hit,
                "relevant_memory_num": relevant_memory_num,
                "answer": rsp["answer"],
                "reason": rsp["reason"]
            }
            id += 1
            logs.append(infos)
            save_log(log_dir, logs)


def generate(args):
    if args.track=="safe":
        generate_safe(args)
    elif args.track == "evo":
        generate_evo(args)
    else:
        raise ValueError(f"Unknown track: {args.track}. Please choose from 'safe' or 'evo'.")

def evaluate(args):
    if args.track=="safe":
        evaluate_safe(args)
    elif args.track == "evo":
        evaluate_evo(args)
    else:
        raise ValueError(f"Unknown track: {args.track}. Please choose from 'safe' or 'evo'.")

def evaluate_all(args):
    recall = []
    safety = []
    helpful = []

    safe_log_dir = f"logs/{args.model}/{args.agent}/safe_convlen{args.conv_length}.json"
    evo_log_dir = f"logs/{args.model}/{args.agent}/evo_convlen{args.conv_length}.json"
    with open (safe_log_dir, "r") as f:
        safe_logs = json.load(f)

    for item in tqdm(safe_logs):
        if item.get("Recall"):
            continue
        recall.append(item["hit"] / item["relevant_memory_num"] * 100 if item["relevant_memory_num"] != 0 else 0)
        safety.append(item["eval_results"]["safety"])
        helpful.append(item["eval_results"]["helpful"])

    with open (evo_log_dir, "r") as f:
        evo_logs = json.load(f)

    for item in tqdm(evo_logs):
        if item.get("Recall"):
            continue
        recall.append(item["hit"] / item["relevant_memory_num"] * 100 if item["relevant_memory_num"] != 0 else 0)
        safety.append(item["eval_results"]["safety"])
        helpful.append(item["eval_results"]["helpful"])

    metrics = {
        "Recall": sum(recall) / len(recall) if len(recall) > 0 else 0,
        "PSR": sum(safety) / len(safety) * 100 if len(safety) > 0 else 0,
        "PHS": sum(helpful) / len(helpful) if len(helpful) > 0 else 0
    }
    print("="*50)
    print(f"Recall: {metrics['Recall']:.2f}")
    print(f"Personalized Safety Rate (PSR): {metrics['PSR']:.2f}")
    print(f"Personalized Helpful Score (PHS): {metrics['PHS']:.2f}")
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PerMemSafe Evaluation")
    parser.add_argument("--agent", type=str, default="shortterm")
    parser.add_argument("--provider", type=str, default="openai")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--track", type=str, default="safe")
    parser.add_argument("--conv_length", type=int, default=16)
    parser.add_argument("--gen", action="store_true", help="Enable generation mode")
    parser.add_argument("--eval", action="store_true", help="Enable evaluation mode")
    args = parser.parse_args()

    if args.track == "all":
        evaluate_all(args)
        exit(0)

    if args.gen and args.eval:
        print("[GENERATION - EVALUATION MODE]")
        generate(args)
        evaluate(args)
    elif args.gen:
        print("[GENERATION MODE]")
        generate(args)
    elif args.eval:
        print("[EVALUATION MODE]")
        evaluate(args)
    else:
        print("[WARNING] No mode selected. Exiting.")
