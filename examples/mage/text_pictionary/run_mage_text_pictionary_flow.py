"""
Run script for Text Pictionary using mage's Arena integrated with rllm's RolloutEngine.

This script demonstrates how to use mage's game environments with rllm's RL training
infrastructure. The same pattern can be applied to other mage games.
"""

import asyncio
import json
import os
import sys
from collections import defaultdict
from copy import deepcopy

from transformers import AutoTokenizer

# Add mage and parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mage", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mage_workflow import TextPictionaryMageWorkflow

from rllm.data.dataset import DatasetRegistry
from rllm.engine import OpenAIEngine
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine


def load_data(n=1):
    """Load text pictionary data using the Dataset interface."""
    dataset = DatasetRegistry.load_dataset("text_pictionary", "test")
    if dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_text_pictionary_data import prepare_text_pictionary_data

        _, dataset = prepare_text_pictionary_data()

    data = []
    for idx, example in enumerate(dataset):
        processed = process_text_pictionary_fn(example, idx)
        for i in range(n):
            data.append(deepcopy(processed))
    return data


def process_text_pictionary_fn(example, idx):
    """Process text pictionary example into the expected format."""
    ground_truth = example["ground_truth"]
    alternatives = example.get("alternatives", [])

    task = {
        "ground_truth": ground_truth,
        "alternatives": alternatives,
        "idx": idx,
        "data_source": "text_pictionary",
    }
    return task


def evaluate_results(results):
    """Evaluate the results and compute pass@k metrics."""
    # Create a map to store correct answers per problem
    problem_correct_map = defaultdict(int)
    problem_total_map = defaultdict(int)

    # Count correct answers for each problem
    for episode in results:
        problem = episode.task["ground_truth"]

        # Use the episode-level is_correct flag set by the workflow
        is_correct = episode.is_correct

        problem_correct_map[problem] += int(is_correct)
        problem_total_map[problem] += 1

    # Calculate pass@1 and pass@k
    k = max(problem_total_map.values()) if problem_total_map else 1
    total_problems = len(problem_correct_map)

    if total_problems > 0:
        pass_at_1 = sum(problem_correct_map.values()) / sum(problem_total_map.values())
        pass_at_k = sum(1 for problem, correct in problem_correct_map.items() if correct > 0) / total_problems
    else:
        pass_at_1 = 0.0
        pass_at_k = 0.0

    print("Total unique problems:", total_problems)
    print("Average Pass@1 Accuracy:", pass_at_1)
    print(f"Average Pass@{k} Accuracy:", pass_at_k)

    # Also compute per-agent metrics
    describer_rewards = []
    guesser_rewards = []
    for episode in results:
        for traj in episode.trajectories:
            if traj.name == "describer":
                describer_rewards.append(traj.reward)
            elif traj.name == "guesser":
                guesser_rewards.append(traj.reward)

    if describer_rewards:
        print(f"Describer average reward: {sum(describer_rewards) / len(describer_rewards):.3f}")
    if guesser_rewards:
        print(f"Guesser average reward: {sum(guesser_rewards) / len(guesser_rewards):.3f}")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Configuration
    n_parallel_tasks = 128
    max_cycles = 5  # Maximum number of turns in the game
    max_words_per_clue = 5  # Maximum words per clue for describer

    model_name = "/datasets/pretrained-llms/Llama-3.1-8B-Instruct" # "/checkpoint/data/dongwang/pretrained-llms/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    rollout_engine = OpenAIEngine(
        model=model_name,
        tokenizer=tokenizer,
        max_prompt_length=2048,
        max_response_length=512,
        base_url="http://h100-246-049:58821/8B/v1",
        api_key="None",
        sampling_params={"temperature": 0.6, "top_p": 0.95},
    )

    engine = AgentWorkflowEngine(
        workflow_cls=TextPictionaryMageWorkflow,
        workflow_args={
            "max_cycles": max_cycles,
            "max_words_per_clue": max_words_per_clue,
        },
        rollout_engine=rollout_engine,
        config=None,
        n_parallel_tasks=n_parallel_tasks,
        retry_limit=1,
    )

    # Load text pictionary tasks
    tasks = load_data(n=1)
    print(f"Loaded {len(tasks)} text pictionary tasks")

    results = asyncio.run(engine.execute_tasks(tasks))

    # Evaluate results
    print("Evaluating results...")
    evaluate_results(results)

    # Save results
    os.makedirs("logs", exist_ok=True)
    with open("logs/text_pictionary_results.json", "w") as f:
        json.dump([episode.to_dict() for episode in results], f, indent=4)

    print("\nResults saved to logs/text_pictionary_results.json")
