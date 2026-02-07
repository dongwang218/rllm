"""
Batch logging utility for storing training batches to SQLite for offline analysis.

This stores human-readable decoded text and key metrics like visualize_trajectories,
making it easy to debug and analyze training data.

Usage:
    from rllm.utils.batch_store import BatchStore

    batch_store = BatchStore(db_path="training-batches.db", tokenizer=tokenizer, sample_rate=0.1)
    batch_store.log_batch(batch, step=global_step, epoch=epoch)
"""

import atexit
import json
import random
import sqlite3
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Any


def _convert_to_serializable(obj: Any) -> Any:
    """Convert numpy/torch objects to JSON-serializable types."""
    import numpy as np

    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if hasattr(obj, "tolist"):  # torch tensors
        return obj.tolist()
    if hasattr(obj, "item"):  # torch scalars
        return obj.item()
    if isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_to_serializable(v) for v in obj]
    return obj


class BatchStore:
    """Store for logging training batches to SQLite with human-readable decoded text."""

    def __init__(
        self,
        db_path: str,
        tokenizer=None,
        sample_rate: float = 1.0,
        random_seed: int | None = None,
        max_queue_size: int = 100,
    ):
        """
        Initialize the batch store.

        Args:
            db_path: Path to SQLite database file.
            tokenizer: Tokenizer for decoding tokens to text. Required for human-readable output.
            sample_rate: Fraction of batches to log (0.0 to 1.0). Default logs all.
            random_seed: Random seed for sampling. If None, uses current time.
            max_queue_size: Maximum number of batches to queue before blocking.
        """
        self.db_path = Path(db_path).expanduser()
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.rng = random.Random(random_seed if random_seed is not None else time.time())

        self._queue: Queue = Queue(maxsize=max_queue_size)
        self._shutdown = threading.Event()
        self._batches_written = 0
        self._batches_queued = 0
        self._worker_thread = threading.Thread(target=self._worker, daemon=True, name="BatchStore-Worker")
        self._worker_thread.start()
        self._logged_once = False

        # Register cleanup
        atexit.register(self.close)

    def _init_db(self, conn: sqlite3.Connection) -> None:
        """Initialize database schema."""
        conn.execute("""
            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY,
                step INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                mode TEXT NOT NULL,
                batch_size INTEGER NOT NULL,
                num_episodes INTEGER NOT NULL,
                num_trajectories INTEGER NOT NULL,
                data TEXT NOT NULL,
                metadata TEXT NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_batches_step ON batches(step)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_batches_epoch ON batches(epoch)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_batches_mode ON batches(mode)")
        conn.commit()

    def _worker(self) -> None:
        """Background worker that writes batches to SQLite."""
        conn = None
        try:
            # Create parent directory if needed
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute("PRAGMA synchronous = NORMAL")
            self._init_db(conn)
            print(f"[BatchStore] Worker initialized, database at {self.db_path}")

            while not self._shutdown.is_set():
                try:
                    item = self._queue.get(timeout=1.0)
                    if item is None:  # Shutdown signal
                        break
                    self._write_batch(conn, item)
                    self._batches_written += 1
                    if self._batches_written % 10 == 0:
                        print(f"[BatchStore] Written {self._batches_written} batches to {self.db_path}")
                    self._queue.task_done()
                except Empty:
                    continue
                except Exception as e:
                    import traceback
                    print(f"[BatchStore] Error writing batch: {e}")
                    traceback.print_exc()
                    self._queue.task_done()

            # Drain remaining items in queue before exiting
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                    if item is not None:
                        self._write_batch(conn, item)
                        self._batches_written += 1
                    self._queue.task_done()
                except Empty:
                    break
                except Exception as e:
                    print(f"[BatchStore] Error draining queue: {e}")
                    self._queue.task_done()

            print(f"[BatchStore] Worker shutting down, total batches written: {self._batches_written}")
        except Exception as e:
            import traceback
            print(f"[BatchStore] Worker failed to initialize: {e}")
            traceback.print_exc()
        finally:
            if conn:
                conn.close()

    def _write_batch(self, conn: sqlite3.Connection, item: dict) -> None:
        """Write a single batch to the database."""
        retries = 3
        while retries > 0:
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO batches
                    (id, step, epoch, mode, batch_size, num_episodes, num_trajectories, data, metadata, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["id"],
                        item["step"],
                        item["epoch"],
                        item["mode"],
                        item["batch_size"],
                        item["num_episodes"],
                        item["num_trajectories"],
                        json.dumps(item["data"]),
                        json.dumps(item["metadata"]),
                        item["created_at"],
                    ),
                )
                conn.commit()
                return
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower() and retries > 1:
                    retries -= 1
                    time.sleep(0.5 * (4 - retries))  # Exponential backoff
                else:
                    raise

    def log_batch(
        self,
        batch,  # DataProto from verl
        step: int,
        epoch: int,
        mode: str = "train",
        batch_id: str | None = None,
        extra_metadata: dict | None = None,
    ) -> bool:
        """
        Log a training batch to the database.

        Args:
            batch: DataProto batch from verl.
            step: Current training step.
            epoch: Current epoch.
            mode: Training mode ("train" or "val").
            batch_id: Optional custom batch ID. If None, auto-generated.
            extra_metadata: Optional extra metadata to store.

        Returns:
            True if batch was logged, False if skipped due to sampling.
        """
        # Apply sampling
        if self.sample_rate < 1.0 and self.rng.random() > self.sample_rate:
            return False

        if batch_id is None:
            batch_id = f"batch_{step}_{epoch}_{int(time.time() * 1000)}"

        # Log once on first batch
        if not self._logged_once:
            print(f"[BatchStore] Logging batches to {self.db_path} (sample_rate={self.sample_rate})")
            self._logged_once = True

        # Extract batch data
        try:
            batch_data = self._extract_batch_data(batch)
        except Exception as e:
            print(f"[BatchStore] Error extracting batch data: {e}")
            import traceback
            traceback.print_exc()
            return False

        # Count unique episodes and trajectories (handle missing attributes)
        non_tensor_batch = getattr(batch, "non_tensor_batch", None) or {}
        episode_ids = non_tensor_batch.get("episode_ids", []) if isinstance(non_tensor_batch, dict) else []
        trajectory_ids = non_tensor_batch.get("trajectory_ids", []) if isinstance(non_tensor_batch, dict) else []
        num_episodes = len(set(episode_ids)) if episode_ids is not None and len(episode_ids) > 0 else 0
        num_trajectories = len(set(trajectory_ids)) if trajectory_ids is not None and len(trajectory_ids) > 0 else 0

        # Build metadata
        metadata = {
            "step": step,
            "epoch": epoch,
            "mode": mode,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        item = {
            "id": batch_id,
            "step": step,
            "epoch": epoch,
            "mode": mode,
            "batch_size": len(batch),
            "num_episodes": num_episodes,
            "num_trajectories": num_trajectories,
            "data": batch_data,
            "metadata": metadata,
            "created_at": time.time(),
        }

        try:
            self._queue.put_nowait(item)
            self._batches_queued += 1
            return True
        except Exception as e:
            print(f"[BatchStore] Queue full, dropping batch {batch_id}: {e}")
            return False

    def _extract_batch_data(self, batch) -> dict:
        """Extract human-readable data from a DataProto batch, similar to visualize_trajectories."""
        samples = []

        # Get batch components
        tensor_batch = getattr(batch, "batch", None)
        non_tensor_batch = getattr(batch, "non_tensor_batch", None) or {}

        if tensor_batch is None:
            return {"samples": samples, "error": "No tensor batch found"}

        # Extract tensors
        prompts = tensor_batch.get("prompts")
        responses = tensor_batch.get("responses")
        attention_mask = tensor_batch.get("attention_mask")
        response_mask = tensor_batch.get("response_mask")  # Loss mask
        token_level_scores = tensor_batch.get("token_level_scores")
        advantages = tensor_batch.get("advantages")  # Advantage values for training

        if prompts is None or responses is None:
            return {"samples": samples, "error": "Missing prompts or responses"}

        batch_size = prompts.shape[0]
        prompt_len = prompts.shape[1]
        resp_len = responses.shape[1]

        # Split attention mask into prompt and response parts
        if attention_mask is not None:
            prompt_attn_mask = attention_mask[:, :prompt_len]
            response_attn_mask = attention_mask[:, -resp_len:]
        else:
            prompt_attn_mask = None
            response_attn_mask = None

        # Extract non-tensor metadata arrays
        # Handle both AgentWorkflowPPOTrainer (episode_ids, trajectory_ids) and
        # AgentPPOTrainer (idxs, step_ids) field naming conventions
        episode_ids = non_tensor_batch.get("episode_ids", None)
        if episode_ids is None:
            # Fall back to idxs for AgentPPOTrainer compatibility
            episode_ids = non_tensor_batch.get("idxs", [None] * batch_size)
        trajectory_ids = non_tensor_batch.get("trajectory_ids", [None] * batch_size)
        step_ids = non_tensor_batch.get("step_ids", [None] * batch_size)
        uid = non_tensor_batch.get("uid", [None] * batch_size)
        is_correct_arr = non_tensor_batch.get("is_correct", [None] * batch_size)
        termination_reasons = non_tensor_batch.get("termination_reasons", [None] * batch_size)
        step_nums = non_tensor_batch.get("step_nums", [None] * batch_size)
        is_last_step = non_tensor_batch.get("is_last_step", [None] * batch_size)
        metrics_arr = non_tensor_batch.get("metrics", [None] * batch_size)
        is_valid_arr = non_tensor_batch.get("is_valid", [None] * batch_size)
        is_pad_step_arr = non_tensor_batch.get("is_pad_step", [None] * batch_size)

        # Extract reward tensors
        traj_rewards = tensor_batch.get("traj_rewards")
        step_rewards = tensor_batch.get("step_rewards")
        token_level_rewards = tensor_batch.get("token_level_rewards")

        for idx in range(batch_size):
            # Determine if this is a complete trajectory based on termination reason
            term_reason = _convert_to_serializable(termination_reasons[idx]) if idx < len(termination_reasons) else None
            is_complete = term_reason == "env_done" if term_reason else None

            sample = {
                "index": idx,
                "episode_id": _convert_to_serializable(episode_ids[idx]) if idx < len(episode_ids) else None,
                "trajectory_id": _convert_to_serializable(trajectory_ids[idx]) if idx < len(trajectory_ids) else None,
                "step_id": _convert_to_serializable(step_ids[idx]) if idx < len(step_ids) else None,
                "uid": _convert_to_serializable(uid[idx]) if idx < len(uid) else None,
                "is_correct": _convert_to_serializable(is_correct_arr[idx]) if idx < len(is_correct_arr) else None,
                "termination_reason": term_reason,
                "is_complete": is_complete,  # True if env_done, False if truncated/timeout/error
                "step_num": _convert_to_serializable(step_nums[idx]) if idx < len(step_nums) else None,
                "is_last_step": _convert_to_serializable(is_last_step[idx]) if idx < len(is_last_step) else None,
                "is_valid": _convert_to_serializable(is_valid_arr[idx]) if idx < len(is_valid_arr) else None,
                "is_pad_step": _convert_to_serializable(is_pad_step_arr[idx]) if idx < len(is_pad_step_arr) else None,
                "metrics": _convert_to_serializable(metrics_arr[idx]) if idx < len(metrics_arr) else None,
            }

            # Decode prompt text
            if self.tokenizer is not None:
                try:
                    prompt_tokens = prompts[idx]
                    if prompt_attn_mask is not None:
                        # Only decode valid tokens (where attention mask is 1)
                        valid_mask = prompt_attn_mask[idx].bool()
                        valid_tokens = [t.item() for t, v in zip(prompt_tokens, valid_mask) if v]
                    else:
                        valid_tokens = [t.item() for t in prompt_tokens]
                    sample["prompt"] = self.tokenizer.decode(valid_tokens, skip_special_tokens=False)
                except Exception as e:
                    sample["prompt"] = f"<decode error: {e}>"

                # Decode response text
                try:
                    resp_tokens = responses[idx]
                    if response_attn_mask is not None:
                        valid_mask = response_attn_mask[idx].bool()
                        valid_tokens = [t.item() for t, v in zip(resp_tokens, valid_mask) if v]
                    else:
                        valid_tokens = [t.item() for t in resp_tokens]
                    sample["response"] = self.tokenizer.decode(valid_tokens, skip_special_tokens=False)
                except Exception as e:
                    sample["response"] = f"<decode error: {e}>"
            else:
                sample["prompt"] = "<no tokenizer provided>"
                sample["response"] = "<no tokenizer provided>"

            # Extract reward info
            if token_level_scores is not None:
                try:
                    scores = token_level_scores[idx]
                    # Find non-zero reward (usually at last token)
                    reward_val = 0.0
                    if response_attn_mask is not None:
                        valid_indices = [i for i, v in enumerate(response_attn_mask[idx].tolist()) if v]
                        for i in valid_indices:
                            val = float(scores[i].item()) if hasattr(scores[i], "item") else float(scores[i])
                            if abs(val) > 1e-9:
                                reward_val = val
                        # Fallback to last valid token
                        if reward_val == 0.0 and valid_indices:
                            reward_val = float(scores[valid_indices[-1]].item()) if hasattr(scores[valid_indices[-1]], "item") else float(scores[valid_indices[-1]])
                    sample["reward"] = reward_val
                except Exception as e:
                    sample["reward"] = f"<error: {e}>"
            else:
                sample["reward"] = None

            # Extract loss mask info (how many tokens are in loss)
            if response_mask is not None:
                try:
                    mask = response_mask[idx]
                    num_loss_tokens = int(mask.sum().item()) if hasattr(mask.sum(), "item") else int(mask.sum())
                    total_resp_tokens = len([1 for v in (response_attn_mask[idx] if response_attn_mask is not None else mask) if v])
                    sample["loss_token_count"] = num_loss_tokens
                    sample["response_token_count"] = total_resp_tokens
                except Exception as e:
                    sample["loss_token_count"] = f"<error: {e}>"

            # Extract advantage (first valid token's advantage - GRPO broadcasts same value to all tokens)
            if advantages is not None:
                try:
                    adv = advantages[idx]
                    if response_mask is not None:
                        mask = response_mask[idx]
                        valid_indices = mask.nonzero(as_tuple=True)[0]
                        if len(valid_indices) > 0:
                            # Just take first valid token's advantage (GRPO broadcasts same value)
                            first_valid_adv = float(adv[valid_indices[0]].item())
                        else:
                            first_valid_adv = 0.0
                    else:
                        first_valid_adv = float(adv[0].item())
                    sample["advantage"] = first_valid_adv
                except Exception as e:
                    sample["advantage"] = f"<error: {e}>"
            else:
                sample["advantage"] = None

            # Extract traj_rewards (sum over response)
            if traj_rewards is not None:
                try:
                    tr = traj_rewards[idx]
                    sample["traj_reward"] = float(tr.sum().item()) if hasattr(tr, "sum") else float(tr)
                except Exception as e:
                    sample["traj_reward"] = f"<error: {e}>"
            else:
                sample["traj_reward"] = None

            # Extract step_rewards (sum over response)
            if step_rewards is not None:
                try:
                    sr = step_rewards[idx]
                    sample["step_reward"] = float(sr.sum().item()) if hasattr(sr, "sum") else float(sr)
                except Exception as e:
                    sample["step_reward"] = f"<error: {e}>"
            else:
                sample["step_reward"] = None

            # Extract token_level_scores (sum over response)
            if token_level_scores is not None:
                try:
                    tls = token_level_scores[idx]
                    sample["token_level_score_sum"] = float(tls.sum().item()) if hasattr(tls, "sum") else float(tls)
                except Exception as e:
                    sample["token_level_score_sum"] = f"<error: {e}>"
            else:
                sample["token_level_score_sum"] = None

            # Extract token_level_rewards (sum over response)
            if token_level_rewards is not None:
                try:
                    tlr = token_level_rewards[idx]
                    sample["token_level_reward_sum"] = float(tlr.sum().item()) if hasattr(tlr, "sum") else float(tlr)
                except Exception as e:
                    sample["token_level_reward_sum"] = f"<error: {e}>"
            else:
                sample["token_level_reward_sum"] = None

            samples.append(sample)

        return {"samples": samples}

    def flush(self, timeout: float = 30.0) -> bool:
        """
        Wait for all queued batches to be written.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            True if flush completed, False if timeout.
        """
        try:
            self._queue.join()
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Shutdown the store and flush remaining batches."""
        queue_size = self._queue.qsize()
        if queue_size > 0:
            print(f"[BatchStore] Closing with {queue_size} batches still in queue, waiting...")
        self._shutdown.set()
        try:
            self._queue.put_nowait(None)  # Signal worker to stop
        except Exception:
            pass
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=30.0)  # Wait up to 30 seconds
            if self._worker_thread.is_alive():
                print(f"[BatchStore] Warning: Worker thread did not shutdown cleanly")
        print(f"[BatchStore] Closed. Batches queued: {self._batches_queued}, written: {self._batches_written}")
