#!/usr/bin/env python3
"""
Pretty print training data samples from batch JSON files.

Usage:
    python beautify_train_data.py <json_file> [--index <sample_index>]
    python beautify_train_data.py sampled_batches.json --index 0
    python beautify_train_data.py sampled_batches.json --index 663
    python beautify_train_data.py sampled_batches.json --list  # List all samples

Examples:
    # Show sample with index 0
    python beautify_train_data.py sampled_batches.json --index 0

    # Show sample with index 663
    python beautify_train_data.py sampled_batches.json --index 663

    # List all samples with their metadata
    python beautify_train_data.py sampled_batches.json --list
"""

import argparse
import json
import re
import sys
from pathlib import Path


# ANSI color codes
class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def parse_chat_messages(text: str) -> list[dict]:
    """Parse <|im_start|>role\ncontent<|im_end|> format into messages."""
    messages = []

    # Pattern to match <|im_start|>role\ncontent<|im_end|>
    pattern = r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)"

    for match in re.finditer(pattern, text, re.DOTALL):
        role = match.group(1)
        content = match.group(2).strip()
        messages.append({"role": role, "content": content})

    return messages


def format_message(msg: dict, msg_idx: int) -> str:
    """Format a single message for display."""
    role = msg["role"]
    content = msg["content"]

    # Color based on role
    if role == "system":
        role_color = Colors.CYAN
    elif role == "user":
        role_color = Colors.GREEN
    elif role == "assistant":
        role_color = Colors.YELLOW
    else:
        role_color = Colors.BLUE

    header = f"{role_color}{Colors.BOLD}[{msg_idx}] {role.upper()}{Colors.RESET}"
    separator = f"{Colors.DIM}{'─' * 60}{Colors.RESET}"

    return f"{header}\n{separator}\n{content}\n"


def print_sample(sample: dict, batch_idx: int = 0):
    """Pretty print a single sample."""
    # Header with metadata
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'═' * 80}{Colors.RESET}")
    print(f"{Colors.HEADER}{Colors.BOLD}SAMPLE {sample.get('index', '?')} (Batch {batch_idx}){Colors.RESET}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'═' * 80}{Colors.RESET}\n")

    # Metadata section
    print(f"{Colors.BOLD}METADATA{Colors.RESET}")
    print(f"{Colors.DIM}{'─' * 40}{Colors.RESET}")

    metadata_fields = [
        ("Episode ID", "episode_id"),
        ("Trajectory ID", "trajectory_id"),
        ("Is Correct", "is_correct"),
        ("Is Complete", "is_complete"),
        ("Termination", "termination_reason"),
        ("Step #", "step_num"),
        ("Is Last Step", "is_last_step"),
        ("Reward", "reward"),
        ("Advantage", "advantage"),
        ("Loss Tokens", "loss_token_count"),
        ("Response Tokens", "response_token_count"),
    ]

    for label, key in metadata_fields:
        value = sample.get(key)
        if value is not None:
            # Color code certain values
            if key == "is_correct":
                value_str = f"{Colors.GREEN}True{Colors.RESET}" if value else f"{Colors.RED}False{Colors.RESET}"
            elif key == "is_complete":
                value_str = f"{Colors.GREEN}Complete{Colors.RESET}" if value else f"{Colors.YELLOW}Partial{Colors.RESET}"
            elif key == "reward":
                if isinstance(value, (int, float)):
                    value_str = f"{Colors.GREEN}{value:.2f}{Colors.RESET}" if value > 0 else f"{Colors.RED}{value:.2f}{Colors.RESET}"
                else:
                    value_str = str(value)
            elif key == "advantage":
                if isinstance(value, (int, float)):
                    value_str = f"{Colors.GREEN}{value:.4f}{Colors.RESET}" if value > 0 else f"{Colors.RED}{value:.4f}{Colors.RESET}"
                else:
                    value_str = str(value)
            else:
                value_str = str(value)
            print(f"  {label}: {value_str}")

    print()

    # Prompt section - parse into messages
    print(f"{Colors.BOLD}PROMPT (as messages){Colors.RESET}")
    print(f"{Colors.DIM}{'─' * 40}{Colors.RESET}\n")

    prompt = sample.get("prompt", "")
    messages = parse_chat_messages(prompt)

    if messages:
        for i, msg in enumerate(messages):
            print(format_message(msg, i))
    else:
        # Fallback: just print the raw prompt
        print(f"{Colors.DIM}(Could not parse messages, showing raw prompt){Colors.RESET}")
        print(prompt)

    print()

    # Response section
    print(f"{Colors.BOLD}RESPONSE{Colors.RESET}")
    print(f"{Colors.DIM}{'─' * 40}{Colors.RESET}\n")

    response = sample.get("response", "")
    # Remove trailing <|im_end|> if present
    response = re.sub(r"<\|im_end\|>\s*$", "", response)

    # Print response with line breaks preserved
    print(f"{Colors.YELLOW}{response}{Colors.RESET}")

    print(f"\n{Colors.HEADER}{'═' * 80}{Colors.RESET}\n")


def list_samples(batches: list):
    """List all samples with summary info."""
    print(f"\n{Colors.BOLD}Available Samples:{Colors.RESET}\n")

    total_samples = 0
    for batch_idx, batch in enumerate(batches):
        samples = batch.get("samples", [])
        print(f"{Colors.CYAN}Batch {batch_idx}{Colors.RESET} (step={batch.get('step')}, epoch={batch.get('epoch')}): {len(samples)} samples")

        for sample in samples[:5]:  # Show first 5 per batch
            idx = sample.get("index", "?")
            is_correct = sample.get("is_correct")
            is_complete = sample.get("is_complete")
            term = sample.get("termination_reason", "?")
            reward = sample.get("reward", 0)

            status = f"{Colors.GREEN}✓{Colors.RESET}" if is_correct else f"{Colors.RED}✗{Colors.RESET}"
            complete = f"{Colors.GREEN}C{Colors.RESET}" if is_complete else f"{Colors.YELLOW}P{Colors.RESET}"
            reward_str = f"{Colors.GREEN}{reward:+.1f}{Colors.RESET}" if reward > 0 else f"{Colors.RED}{reward:+.1f}{Colors.RESET}"

            traj_id = sample.get("trajectory_id", "")
            agent = traj_id.split("_")[-1] if "_" in traj_id else "?"

            print(f"  [{idx:3}] {status} {complete} {reward_str:>8}  {agent:12} {term}")

        if len(samples) > 5:
            print(f"  ... and {len(samples) - 5} more samples")

        total_samples += len(samples)
        print()

    print(f"Total: {len(batches)} batches, {total_samples} samples")


def main():
    parser = argparse.ArgumentParser(
        description="Pretty print training data samples from batch JSON files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("json_file", help="Path to the JSON file (e.g., sampled_batches.json)")
    parser.add_argument("--index", "-i", type=int, default=None, help="Sample index (the 'index' field value, e.g., 663)")
    parser.add_argument("--batch", "-b", type=int, default=0, help="Batch index (default: 0)")
    parser.add_argument("--list", "-l", action="store_true", help="List all samples")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")

    args = parser.parse_args()

    # Disable colors if requested or not a TTY
    if args.no_color or not sys.stdout.isatty():
        Colors.HEADER = ""
        Colors.BLUE = ""
        Colors.CYAN = ""
        Colors.GREEN = ""
        Colors.YELLOW = ""
        Colors.RED = ""
        Colors.BOLD = ""
        Colors.DIM = ""
        Colors.RESET = ""

    # Load JSON file
    json_path = Path(args.json_file)
    if not json_path.exists():
        print(f"Error: File not found: {json_path}", file=sys.stderr)
        sys.exit(1)

    with open(json_path) as f:
        data = json.load(f)

    # Handle both list of batches and single batch
    if isinstance(data, list):
        batches = data
    elif isinstance(data, dict) and "samples" in data:
        batches = [data]
    else:
        print(f"Error: Unexpected JSON structure", file=sys.stderr)
        sys.exit(1)

    # List mode
    if args.list:
        list_samples(batches)
        return

    # Build index lookup across all batches
    index_to_sample = {}
    for batch_idx, batch in enumerate(batches):
        for sample in batch.get("samples", []):
            sample_index = sample.get("index")
            if sample_index is not None:
                index_to_sample[sample_index] = (sample, batch_idx)

    # If no index specified, show first sample from first batch
    if args.index is None:
        batch = batches[args.batch]
        samples = batch.get("samples", [])
        if not samples:
            print(f"Error: No samples in batch {args.batch}", file=sys.stderr)
            sys.exit(1)
        sample = samples[0]
        print_sample(sample, args.batch)
        return

    # Look up sample by index field value
    if args.index not in index_to_sample:
        available = sorted(index_to_sample.keys())
        print(f"Error: Sample with index {args.index} not found", file=sys.stderr)
        if available:
            print(f"Available indices: {available[:10]}{'...' if len(available) > 10 else ''}", file=sys.stderr)
        sys.exit(1)

    sample, batch_idx = index_to_sample[args.index]
    print_sample(sample, batch_idx)


if __name__ == "__main__":
    main()
