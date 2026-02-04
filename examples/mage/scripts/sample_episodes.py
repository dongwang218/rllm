#!/usr/bin/env python3
"""
Sample episodes from the trace database and export to readable JSON.

Usage:
    python sample_episodes.py <db_path> [--output <output.json>] [--k <num_samples>] [--random]

Examples:
    # Sample 10 random episodes
    python sample_episodes.py mage-decrypto-eval-traces.db --k 10 --random

    # Get the latest 5 episodes
    python sample_episodes.py mage-decrypto-eval-traces.db --k 5

    # Export all episodes
    python sample_episodes.py mage-decrypto-eval-traces.db --k -1
"""

import argparse
import json
import random
import sqlite3
import sys
import time
from pathlib import Path


def connect_with_retry(db_path: str, max_retries: int = 5, retry_delay: float = 1.0):
    """Connect to SQLite database with retry logic for locked database."""
    for attempt in range(max_retries):
        try:
            conn = sqlite3.connect(db_path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            # Set pragmas for read-only access
            conn.execute("PRAGMA busy_timeout = 30000")  # 30 seconds
            conn.execute("PRAGMA journal_mode = DELETE")
            return conn
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower() and attempt < max_retries - 1:
                print(f"Database locked, retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                raise
    raise sqlite3.OperationalError(f"Failed to connect after {max_retries} attempts")


def fetch_episodes(conn, k: int = 10, random_sample: bool = False):
    """Fetch episodes from the database."""
    cursor = conn.cursor()

    # Get total count
    cursor.execute("SELECT COUNT(*) FROM traces WHERE namespace = 'mage'")
    total_count = cursor.fetchone()[0]
    print(f"Total episodes in database: {total_count}")

    if total_count == 0:
        return []

    # Determine how many to fetch
    if k <= 0 or k > total_count:
        k = total_count

    if random_sample:
        # Fetch all IDs and randomly sample
        cursor.execute("SELECT id FROM traces WHERE namespace = 'mage'")
        all_ids = [row[0] for row in cursor.fetchall()]
        sampled_ids = random.sample(all_ids, min(k, len(all_ids)))

        # Fetch the sampled traces
        placeholders = ",".join("?" * len(sampled_ids))
        cursor.execute(
            f"SELECT id, data, metadata, created_at FROM traces WHERE id IN ({placeholders})",
            sampled_ids
        )
    else:
        # Fetch latest k episodes
        cursor.execute(
            "SELECT id, data, metadata, created_at FROM traces WHERE namespace = 'mage' ORDER BY created_at DESC LIMIT ?",
            (k,)
        )

    rows = cursor.fetchall()
    return rows


def parse_episode(row) -> dict:
    """Parse a database row into a readable episode dict."""
    trace_id = row["id"]
    data_str = row["data"]
    metadata_str = row["metadata"]
    created_at = row["created_at"]

    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        data = {"raw": data_str}

    try:
        metadata = json.loads(metadata_str)
    except json.JSONDecodeError:
        metadata = {"raw": metadata_str}

    # Extract the episode content from the OpenAI-compatible format
    episode_content = None
    task_content = None

    # Parse input (task)
    if "input" in data:
        input_data = data["input"]
        if isinstance(input_data, dict) and "messages" in input_data:
            messages = input_data["messages"]
            if messages and isinstance(messages[0], dict):
                content = messages[0].get("content", "")
                try:
                    task_content = json.loads(content)
                except (json.JSONDecodeError, TypeError):
                    task_content = content

    # Parse output (episode data)
    if "output" in data:
        output_data = data["output"]
        if isinstance(output_data, dict) and "message" in output_data:
            content = output_data["message"].get("content", "")
            try:
                episode_content = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                episode_content = content

    return {
        "trace_id": trace_id,
        "created_at": created_at,
        "metadata": metadata,
        "task": task_content,
        "episode": episode_content,
    }


def format_episode_readable(episode: dict) -> dict:
    """Format episode for human-readable output."""
    result = {
        "trace_id": episode["trace_id"],
        "metadata": episode["metadata"],
        "task": episode["task"],
    }

    ep_data = episode.get("episode")
    if ep_data and isinstance(ep_data, dict):
        result["episode_id"] = ep_data.get("episode_id")
        result["is_correct"] = ep_data.get("is_correct")
        result["termination_reason"] = ep_data.get("termination_reason")
        result["metrics"] = ep_data.get("metrics")

        # Format trajectories
        trajectories = []
        for traj in ep_data.get("trajectories", []):
            traj_formatted = {
                "agent_name": traj.get("agent_name"),
                "reward": traj.get("reward"),
                "steps": []
            }
            for step in traj.get("steps", []):
                step_formatted = {
                    "action": step.get("action"),
                    "observation": step.get("observation"),
                    "reward": step.get("reward"),
                    "done": step.get("done"),
                }
                # Include chat_completions if present (can be verbose)
                if step.get("chat_completions"):
                    step_formatted["chat_completions"] = step["chat_completions"]
                traj_formatted["steps"].append(step_formatted)
            trajectories.append(traj_formatted)
        result["trajectories"] = trajectories

        # Include mage_rounds if present
        if ep_data.get("mage_rounds"):
            result["mage_rounds"] = ep_data["mage_rounds"]

    return result


def main():
    parser = argparse.ArgumentParser(description="Sample episodes from trace database")
    parser.add_argument("db_path", help="Path to SQLite trace database")
    parser.add_argument("--output", "-o", default="sampled_episodes.json", help="Output JSON file")
    parser.add_argument("--k", "-k", type=int, default=10, help="Number of episodes to sample (-1 for all)")
    parser.add_argument("--random", "-r", action="store_true", help="Random sample instead of latest")
    parser.add_argument("--compact", "-c", action="store_true", help="Compact JSON output (no indentation)")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"Error: Database not found: {db_path}")
        sys.exit(1)

    print(f"Connecting to database: {db_path}")
    try:
        conn = connect_with_retry(str(db_path))
    except sqlite3.OperationalError as e:
        print(f"Error: Failed to connect to database: {e}")
        sys.exit(1)

    try:
        print(f"Fetching {'random' if args.random else 'latest'} {args.k if args.k > 0 else 'all'} episodes...")
        rows = fetch_episodes(conn, k=args.k, random_sample=args.random)

        if not rows:
            print("No episodes found in database")
            sys.exit(0)

        print(f"Parsing {len(rows)} episodes...")
        episodes = []
        for row in rows:
            parsed = parse_episode(row)
            formatted = format_episode_readable(parsed)
            episodes.append(formatted)

        # Write output
        output_path = Path(args.output)
        indent = None if args.compact else 2
        with open(output_path, "w") as f:
            json.dump(episodes, f, indent=indent, ensure_ascii=False)

        print(f"Saved {len(episodes)} episodes to {output_path}")

        # Print summary
        correct_count = sum(1 for ep in episodes if ep.get("is_correct"))
        print(f"\nSummary:")
        print(f"  Total episodes: {len(episodes)}")
        print(f"  Correct: {correct_count} ({100*correct_count/len(episodes):.1f}%)")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
