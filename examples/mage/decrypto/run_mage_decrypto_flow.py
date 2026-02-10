"""
Run script for Decrypto using mage's Arena integrated with rllm's RolloutEngine.

This script demonstrates how to use mage's Decrypto game environment with rllm's
inference infrastructure. Decrypto is a 3-agent game where:
- Encoder and Decoder work together to communicate secret codes via hints
- Interceptor tries to guess the codes by observing the hints

The encoder and decoder share the same reward, while the interceptor has opposite reward.

This script supports using separate models for encoder, decoder, and interceptor,
which is useful for:
- Evaluating trained models against a fixed opponent
- Using different model sizes or configurations for each agent
- Self-play with different checkpoints
"""

import asyncio
import json
import os
import sys
from collections import defaultdict
from copy import deepcopy
import fire

from transformers import AutoTokenizer

# Add mage and parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mage_workflow import DecryptoMageWorkflow

from rllm.data.dataset import DatasetRegistry
from rllm.engine import OpenAIEngine
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine


def load_data(n=1):
    """Load decrypto data using the Dataset interface."""
    dataset = DatasetRegistry.load_dataset("decrypto", "test")
    if dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_decrypto_data import prepare_decrypto_data

        _, dataset = prepare_decrypto_data()

    data = []
    for idx, example in enumerate(dataset):
        processed = process_decrypto_fn(example, idx)
        for i in range(n):
            data.append(deepcopy(processed))
    return data


def process_decrypto_fn(example, idx):
    """Process decrypto example into the expected format."""
    keywords = example["keywords"]

    task = {
        "keywords": keywords,
        "idx": idx,
        "data_source": "decrypto",
    }
    return task


def evaluate_results(results):
    """Evaluate the results and compute metrics."""
    # Track wins/losses for encoder-decoder team
    encoder_decoder_wins = 0
    interceptor_wins = 0
    total_games = len(results)

    # Per-agent reward tracking
    agent_rewards = defaultdict(list)

    # Detailed metrics
    interceptions = 0
    miscommunications = 0

    for episode in results:
        # Check if encoder-decoder team won
        is_correct = episode.is_correct
        if is_correct:
            encoder_decoder_wins += 1
        else:
            interceptor_wins += 1

        # Track rewards per agent
        for traj in episode.trajectories:
            agent_rewards[traj.name].append(traj.reward)

        # Extract metrics from episode
        metrics = episode.metrics or {}
        if metrics.get("e_interceptions", False):
            interceptions += 1
        if metrics.get("e_miscommunications", False):
            miscommunications += 1

    print(f"\n{'='*50}")
    print("DECRYPTO EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Total games played: {total_games}")
    print(f"\nTeam Performance:")
    print(f"  Encoder-Decoder wins: {encoder_decoder_wins} ({100*encoder_decoder_wins/total_games:.1f}%)")
    print(f"  Interceptor wins: {interceptor_wins} ({100*interceptor_wins/total_games:.1f}%)")

    print(f"\nWin Conditions:")
    print(f"  Games won by interception: {interceptions}")
    print(f"  Games won by miscommunication: {miscommunications}")

    print(f"\nPer-Agent Average Rewards:")
    for agent_name in ["encoder", "decoder", "interceptor"]:
        rewards = agent_rewards.get(agent_name, [])
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            print(f"  {agent_name}: {avg_reward:.3f}")

    return {
        "encoder_decoder_win_rate": encoder_decoder_wins / total_games if total_games > 0 else 0,
        "interceptor_win_rate": interceptor_wins / total_games if total_games > 0 else 0,
        "total_games": total_games,
    }


def main(
    # Model configuration for encoder
    encoder_model: str = "/datasets/pretrained-llms/Qwen3-4B-Instruct-2507",
    encoder_base_url: str = "http://localhost:8000/v1",
    # Model configuration for decoder (defaults to encoder if not specified)
    decoder_model: str | None = None,
    decoder_base_url: str | None = None,
    # Model configuration for interceptor
    interceptor_model: str | None = None,
    interceptor_base_url: str | None = None,
    trace_db_path: str | None = None,  # Optional path to SQLite database for storing traces
):
    """Run Decrypto evaluation with separate models for each agent.

    Args:
        output_dir: Directory to save results.
        encoder_model: Model path for encoder.
        encoder_base_url: API endpoint for encoder.
        decoder_model: Model path for decoder (defaults to encoder_model if None).
        decoder_base_url: API endpoint for decoder (defaults to encoder_base_url if None).
        interceptor_model: Model path for interceptor (defaults to encoder_model if None).
        interceptor_base_url: API endpoint for interceptor (defaults to encoder_base_url if None).
        trace_db_path: Optional path to SQLite database for storing traces.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Default decoder to encoder if not specified
    if decoder_model is None:
        decoder_model = encoder_model
    if decoder_base_url is None:
        decoder_base_url = encoder_base_url

    # Default interceptor to encoder if not specified
    if interceptor_model is None:
        interceptor_model = encoder_model
    if interceptor_base_url is None:
        interceptor_base_url = encoder_base_url

    # Configuration
    n_parallel_tasks = 256
    max_turns = 5  # Maximum number of turns in the game
    max_response_length = 8192
    max_prompt_length = 16400
    # Create encoder rollout engine
    encoder_tokenizer = AutoTokenizer.from_pretrained(encoder_model)
    encoder_engine = OpenAIEngine(
        model=encoder_model,
        tokenizer=encoder_tokenizer,
        max_prompt_length=max_prompt_length,
        max_response_length=max_response_length,
        base_url=encoder_base_url,
        api_key="None",
        sampling_params={"temperature": 0.6, "top_p": 0.95},
    )

    # Create decoder rollout engine (may be same as encoder)
    decoder_engine = None
    if decoder_model != encoder_model or decoder_base_url != encoder_base_url:
        decoder_tokenizer = AutoTokenizer.from_pretrained(decoder_model)
        decoder_engine = OpenAIEngine(
            model=decoder_model,
            tokenizer=decoder_tokenizer,
            max_prompt_length=max_prompt_length,
            max_response_length=max_response_length,
            base_url=decoder_base_url,
            api_key="None",
            sampling_params={"temperature": 0.6, "top_p": 0.95},
        )
        print(f"Using separate decoder engine: {decoder_model} @ {decoder_base_url}")

    # Create interceptor rollout engine (may be same as encoder)
    interceptor_engine = None
    if interceptor_model != encoder_model or interceptor_base_url != encoder_base_url:
        interceptor_tokenizer = AutoTokenizer.from_pretrained(interceptor_model)
        interceptor_engine = OpenAIEngine(
            model=interceptor_model,
            tokenizer=interceptor_tokenizer,
            max_prompt_length=max_prompt_length,
            max_response_length=max_response_length,
            base_url=interceptor_base_url,
            api_key="None",
            sampling_params={"temperature": 0.6, "top_p": 0.95},
        )
        print(f"Using separate interceptor engine: {interceptor_model} @ {interceptor_base_url}")

    # Build agent_rollout_engines dict for agents with separate engines
    agent_rollout_engines = {}
    if decoder_engine:
        agent_rollout_engines["decoder"] = decoder_engine
    if interceptor_engine:
        agent_rollout_engines["interceptor"] = interceptor_engine

    engine = AgentWorkflowEngine(
        workflow_cls=DecryptoMageWorkflow,
        workflow_args={
            "max_turns": max_turns,
            "agent_rollout_engines": agent_rollout_engines,
            "trace_db_path": trace_db_path,
        },
        rollout_engine=encoder_engine,  # Default engine (used for encoder, and others if not specified)
        config=None,
        n_parallel_tasks=n_parallel_tasks,
        retry_limit=1,
    )

    # Load decrypto tasks
    tasks = load_data(n=1)
    print(f"Loaded {len(tasks)} decrypto tasks")
    print(f"Encoder model: {encoder_model} @ {encoder_base_url}")
    print(f"Decoder model: {decoder_model} @ {decoder_base_url}")
    print(f"Interceptor model: {interceptor_model} @ {interceptor_base_url}")
    if trace_db_path:
        print(f"Trace DB path: {trace_db_path}")

    results = asyncio.run(engine.execute_tasks(tasks))

    # Evaluate results
    print("Evaluating results...")
    metrics = evaluate_results(results)

    # Save results
    with open("decrypto_results.json", "w") as f:
        json.dump([episode.to_dict() for episode in results], f, indent=4)

    print("\nResults saved to decrypto_results.json")

if __name__ == "__main__":
    fire.Fire(main)