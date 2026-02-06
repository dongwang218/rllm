#!/usr/bin/env python3
"""
Sample episodes or batches from SQLite databases and export to readable JSON.

Usage:
    # Sample episodes from trace database
    python sample_traces.py episodes <db_path> [--output <output.json>] [--k <num>] [--random]

    # Sample batches from batch database
    python sample_traces.py batches <db_path> [--output <output.json>] [--k <num>] [--random]

    # Filter with arbitrary SQL WHERE clause
    python sample_traces.py episodes <db_path> --where "id LIKE 'bb73f1a5%'"

Examples:
    # Sample 10 random episodes
    python sample_traces.py episodes mage-traces.db --k 10 --random

    # Get the latest 5 batches
    python sample_traces.py batches training-batches.db --k 5

    # Export all episodes
    python sample_traces.py episodes mage-traces.db --k -1

    # Filter episodes by id prefix
    python sample_traces.py episodes mage-traces.db --where "id LIKE 'bb73f1a5%'"

    # Filter episodes by episode_id (task_uuid:rollout_index)
    python sample_traces.py episodes mage-traces.db --episode-id "bb73f1a5-bb24-415a-8dc4-e3bf571b33f3:"

    # Filter episodes by termination reason
    python sample_traces.py episodes mage-traces.db --termination-reason MAX_PROMPT_LENGTH_EXCEEDED

    # Filter batches by step range
    python sample_traces.py batches training-batches.db --where "step >= 100 AND step < 200"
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
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute("PRAGMA journal_mode = DELETE")
            return conn
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower() and attempt < max_retries - 1:
                print(f"Database locked, retrying in {retry_delay}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise
    raise sqlite3.OperationalError(f"Failed to connect after {max_retries} attempts")


# =============================================================================
# Episode Functions
# =============================================================================


def fetch_episodes(conn, k: int = 10, random_sample: bool = False, where_clause: str = None, episode_id_prefix: str = None):
    """Fetch episodes from the traces table.

    Args:
        conn: Database connection
        k: Number of episodes to fetch (-1 for all)
        random_sample: Whether to randomly sample
        where_clause: SQL WHERE clause for filtering traces table
        episode_id_prefix: Filter by episode_id prefix via trace_sessions table
    """
    cursor = conn.cursor()

    # Build base WHERE condition
    base_condition = "namespace = 'mage'"
    if where_clause:
        full_condition = f"{base_condition} AND ({where_clause})"
    else:
        full_condition = base_condition

    # If filtering by episode_id, use trace_sessions table for efficient lookup
    if episode_id_prefix:
        # Use LIKE query on session_uid in trace_sessions table
        cursor.execute(
            f"""SELECT COUNT(DISTINCT t.id) FROM traces t
                JOIN trace_sessions ts ON t.id = ts.trace_id
                WHERE {full_condition} AND ts.session_uid LIKE ?""",
            (f"{episode_id_prefix}%",)
        )
    else:
        cursor.execute(f"SELECT COUNT(*) FROM traces WHERE {full_condition}")

    total_count = cursor.fetchone()[0]
    print(f"Total episodes matching filter: {total_count}")

    if total_count == 0:
        return []

    if k <= 0 or k > total_count:
        k = total_count

    if episode_id_prefix:
        # Query via trace_sessions join
        if random_sample:
            cursor.execute(
                f"""SELECT DISTINCT t.id FROM traces t
                    JOIN trace_sessions ts ON t.id = ts.trace_id
                    WHERE {full_condition} AND ts.session_uid LIKE ?""",
                (f"{episode_id_prefix}%",)
            )
            all_ids = [row[0] for row in cursor.fetchall()]
            sampled_ids = random.sample(all_ids, min(k, len(all_ids)))
            placeholders = ",".join("?" * len(sampled_ids))
            cursor.execute(
                f"SELECT id, data, metadata, created_at FROM traces WHERE id IN ({placeholders})",
                sampled_ids
            )
        else:
            cursor.execute(
                f"""SELECT DISTINCT t.id, t.data, t.metadata, t.created_at FROM traces t
                    JOIN trace_sessions ts ON t.id = ts.trace_id
                    WHERE {full_condition} AND ts.session_uid LIKE ?
                    ORDER BY t.created_at DESC LIMIT ?""",
                (f"{episode_id_prefix}%", k)
            )
    elif random_sample:
        cursor.execute(f"SELECT id FROM traces WHERE {full_condition}")
        all_ids = [row[0] for row in cursor.fetchall()]
        sampled_ids = random.sample(all_ids, min(k, len(all_ids)))
        placeholders = ",".join("?" * len(sampled_ids))
        cursor.execute(
            f"SELECT id, data, metadata, created_at FROM traces WHERE id IN ({placeholders})",
            sampled_ids
        )
    else:
        cursor.execute(
            f"SELECT id, data, metadata, created_at FROM traces WHERE {full_condition} ORDER BY created_at DESC LIMIT ?",
            (k,)
        )

    return cursor.fetchall()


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
                if step.get("chat_completions"):
                    step_formatted["chat_completions"] = step["chat_completions"]
                traj_formatted["steps"].append(step_formatted)
            trajectories.append(traj_formatted)
        result["trajectories"] = trajectories

        if ep_data.get("mage_rounds"):
            result["mage_rounds"] = ep_data["mage_rounds"]

    return result


# =============================================================================
# Batch Functions
# =============================================================================


def fetch_batches(conn, k: int = 10, random_sample: bool = False, where_clause: str = None):
    """Fetch batches from the batches table."""
    cursor = conn.cursor()

    # Build WHERE condition
    if where_clause:
        full_condition = f"WHERE {where_clause}"
        count_condition = f"WHERE {where_clause}"
    else:
        full_condition = ""
        count_condition = ""

    cursor.execute(f"SELECT COUNT(*) FROM batches {count_condition}")
    total_count = cursor.fetchone()[0]
    print(f"Total batches matching filter: {total_count}")

    if total_count == 0:
        return []

    if k <= 0 or k > total_count:
        k = total_count

    if random_sample:
        cursor.execute(f"SELECT id FROM batches {full_condition}")
        all_ids = [row[0] for row in cursor.fetchall()]
        sampled_ids = random.sample(all_ids, min(k, len(all_ids)))
        placeholders = ",".join("?" * len(sampled_ids))
        cursor.execute(
            f"SELECT * FROM batches WHERE id IN ({placeholders})",
            sampled_ids
        )
    else:
        if where_clause:
            cursor.execute(
                f"SELECT * FROM batches WHERE {where_clause} ORDER BY created_at DESC LIMIT ?",
                (k,)
            )
        else:
            cursor.execute(
                "SELECT * FROM batches ORDER BY created_at DESC LIMIT ?",
                (k,)
            )

    return cursor.fetchall()


def format_batch_readable(row) -> dict:
    """Format batch for human-readable output."""
    data_str = row["data"]
    metadata_str = row["metadata"]

    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        data = {"raw": data_str}

    try:
        metadata = json.loads(metadata_str)
    except json.JSONDecodeError:
        metadata = {"raw": metadata_str}

    result = {
        "batch_id": row["id"],
        "step": row["step"],
        "epoch": row["epoch"],
        "mode": row["mode"],
        "batch_size": row["batch_size"],
        "num_episodes": row["num_episodes"],
        "num_trajectories": row["num_trajectories"],
        "created_at": row["created_at"],
        "metadata": metadata,
    }

    # New format: samples array with decoded text
    if "samples" in data:
        samples = data["samples"]
        result["samples"] = samples

        # Compute summary statistics
        if samples:
            complete_count = sum(1 for s in samples if s.get("is_complete") is True)
            correct_count = sum(1 for s in samples if s.get("is_correct") is True)
            advantages = [s.get("advantage") for s in samples if isinstance(s.get("advantage"), (int, float))]
            rewards = [s.get("reward") for s in samples if isinstance(s.get("reward"), (int, float))]

            result["summary"] = {
                "total_samples": len(samples),
                "complete_trajectories": complete_count,
                "partial_trajectories": len(samples) - complete_count,
                "correct_count": correct_count,
                "accuracy": correct_count / len(samples) if samples else 0,
                "mean_advantage": sum(advantages) / len(advantages) if advantages else None,
                "mean_reward": sum(rewards) / len(rewards) if rewards else None,
            }

            # Group by termination reason
            termination_counts = {}
            for s in samples:
                tr = s.get("termination_reason", "unknown")
                termination_counts[tr] = termination_counts.get(tr, 0) + 1
            result["summary"]["termination_counts"] = termination_counts

    # Legacy format: tensor_batch and non_tensor_batch
    elif "non_tensor_batch" in data:
        ntb = data["non_tensor_batch"]
        result["episode_ids"] = ntb.get("episode_ids")
        result["trajectory_ids"] = ntb.get("trajectory_ids")
        result["is_correct"] = ntb.get("is_correct")
        result["is_last_step"] = ntb.get("is_last_step")
        result["step_nums"] = ntb.get("step_nums")
        result["termination_reasons"] = ntb.get("termination_reasons")
        result["metrics"] = ntb.get("metrics")

        if "tensor_batch" in data:
            tb = data["tensor_batch"]
            result["advantages"] = tb.get("advantages")
            result["step_rewards"] = tb.get("step_rewards")
            result["traj_rewards"] = tb.get("traj_rewards")
            result["returns"] = tb.get("returns")

    return result


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Sample episodes or batches from trace databases")
    parser.add_argument("type", choices=["episodes", "batches"], help="Type of data to sample")
    parser.add_argument("db_path", help="Path to SQLite database")
    parser.add_argument("--output", "-o", default=None, help="Output JSON file (default: sampled_<type>.json)")
    parser.add_argument("--k", "-k", type=int, default=10, help="Number of samples (-1 for all)")
    parser.add_argument("--random", "-r", action="store_true", help="Random sample instead of latest")
    parser.add_argument("--where", "-w", default=None, help="SQL WHERE clause for filtering (e.g., \"id LIKE 'bb73f1a5%%'\")")
    parser.add_argument("--episode-id", "-e", default=None, help="Filter by episode_id prefix (e.g., 'bb73f1a5-bb24-415a-8dc4-e3bf571b33f3:')")
    parser.add_argument("--termination-reason", "-t", default=None, help="Filter by termination reason (e.g., 'MAX_PROMPT_LENGTH_EXCEEDED', 'ENV_DONE')")
    parser.add_argument("--compact", "-c", action="store_true", help="Compact JSON output")
    parser.add_argument("--full", "-f", action="store_true", help="Include full data (can be large)")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"Error: Database not found: {db_path}")
        sys.exit(1)

    output_path = args.output or f"sampled_{args.type}.json"

    print(f"Connecting to database: {db_path}")
    try:
        conn = connect_with_retry(str(db_path))
    except sqlite3.OperationalError as e:
        print(f"Error: Failed to connect to database: {e}")
        sys.exit(1)

    try:
        sample_type = "random" if args.random else "latest"
        k_str = str(args.k) if args.k > 0 else "all"
        filter_parts = []
        if args.where:
            filter_parts.append(f"sql: {args.where}")
        if args.episode_id:
            filter_parts.append(f"episode_id: {args.episode_id}*")
        if args.termination_reason:
            filter_parts.append(f"termination_reason: {args.termination_reason}")
        filter_msg = f" (filter: {', '.join(filter_parts)})" if filter_parts else ""
        print(f"Fetching {sample_type} {k_str} {args.type}{filter_msg}...")

        if args.type == "episodes":
            # If filtering by termination_reason, fetch all and filter in Python
            fetch_k = -1 if args.termination_reason else args.k
            rows = fetch_episodes(
                conn,
                k=fetch_k,
                random_sample=args.random,
                where_clause=args.where,
                episode_id_prefix=args.episode_id
            )
            if not rows:
                print("No episodes found matching filter")
                sys.exit(0)

            print(f"Parsing {len(rows)} episodes...")
            results = []
            seen_termination_reasons = set()  # Track unique termination reasons for debugging
            for row in rows:
                parsed = parse_episode(row)
                formatted = format_episode_readable(parsed)

                # Track termination reasons for debugging
                tr = formatted.get("termination_reason")
                if tr:
                    seen_termination_reasons.add(tr)

                # Filter by termination_reason if specified (case-insensitive)
                if args.termination_reason:
                    if not tr or tr.lower() != args.termination_reason.lower():
                        continue

                results.append(formatted)

                # Stop if we have enough after filtering
                if args.termination_reason and args.k > 0 and len(results) >= args.k:
                    break

            if not results:
                if args.termination_reason and seen_termination_reasons:
                    print(f"No episodes found with termination_reason={args.termination_reason}")
                    print(f"Available termination_reasons: {sorted(seen_termination_reasons)}")
                else:
                    print("No episodes found matching filter")
                sys.exit(0)

            # Print summary
            correct_count = sum(1 for ep in results if ep.get("is_correct"))
            print(f"\nSummary:")
            print(f"  Total episodes: {len(results)}")
            print(f"  Correct: {correct_count} ({100*correct_count/len(results):.1f}%)")

        else:  # batches
            rows = fetch_batches(conn, k=args.k, random_sample=args.random, where_clause=args.where)
            if not rows:
                print("No batches found matching filter")
                sys.exit(0)

            print(f"Parsing {len(rows)} batches...")
            results = []
            for row in rows:
                formatted = format_batch_readable(row)
                results.append(formatted)

            # Print summary
            total_samples = sum(b.get("batch_size", 0) for b in results)
            total_episodes = sum(b.get("num_episodes", 0) for b in results)
            print(f"\nSummary:")
            print(f"  Total batches: {len(results)}")
            print(f"  Total samples: {total_samples}")
            print(f"  Total episodes: {total_episodes}")

            # Aggregate summary statistics from new format
            all_complete = 0
            all_partial = 0
            all_correct = 0
            all_advantages = []
            all_rewards = []
            all_termination_counts = {}

            for b in results:
                summary = b.get("summary", {})
                if summary:
                    all_complete += summary.get("complete_trajectories", 0)
                    all_partial += summary.get("partial_trajectories", 0)
                    all_correct += summary.get("correct_count", 0)
                    if summary.get("mean_advantage") is not None:
                        all_advantages.append(summary["mean_advantage"])
                    if summary.get("mean_reward") is not None:
                        all_rewards.append(summary["mean_reward"])
                    for tr, cnt in summary.get("termination_counts", {}).items():
                        all_termination_counts[tr] = all_termination_counts.get(tr, 0) + cnt

            if all_complete + all_partial > 0:
                print(f"  Complete trajectories: {all_complete}")
                print(f"  Partial trajectories: {all_partial}")
                print(f"  Correct: {all_correct} ({100*all_correct/total_samples:.1f}%)" if total_samples > 0 else "")
                if all_advantages:
                    print(f"  Mean advantage: {sum(all_advantages)/len(all_advantages):.4f}")
                if all_rewards:
                    print(f"  Mean reward: {sum(all_rewards)/len(all_rewards):.4f}")
                if all_termination_counts:
                    print(f"  Termination reasons: {all_termination_counts}")

        # Write output
        indent = None if args.compact else 2
        with open(output_path, "w") as f:
            json.dump(results, f, indent=indent, ensure_ascii=False)

        print(f"\nSaved {len(results)} {args.type} to {output_path}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
