"""
Batch logging utility for storing training batches to SQLite for offline analysis.

This allows you to:
1. Understand advantage calculation across episodes
2. Analyze whether batches contain partial trajectories
3. Debug training data issues

Usage:
    from rllm.sdk.store.batch_store import BatchStore

    batch_store = BatchStore(db_path="training-batches.db", sample_rate=0.1)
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

import numpy as np


def _convert_to_serializable(obj: Any) -> Any:
    """Convert numpy/torch objects to JSON-serializable types."""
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
    """Store for logging training batches to SQLite with downsampling support."""

    def __init__(
        self,
        db_path: str,
        sample_rate: float = 1.0,
        random_seed: int | None = None,
        max_queue_size: int = 100,
    ):
        """
        Initialize the batch store.

        Args:
            db_path: Path to SQLite database file.
            sample_rate: Fraction of batches to log (0.0 to 1.0). Default logs all.
            random_seed: Random seed for sampling. If None, uses current time.
            max_queue_size: Maximum number of batches to queue before blocking.
        """
        self.db_path = Path(db_path).expanduser()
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
        """Extract all relevant data from a DataProto batch."""
        data = {
            "tensor_batch": {},
            "non_tensor_batch": {},
            "meta_info": {},
        }

        # Extract tensor batch (convert to lists for JSON)
        # Use 'is not None' instead of truthy check since TensorDict doesn't support bool conversion
        if hasattr(batch, "batch") and batch.batch is not None:
            for key, value in batch.batch.items():
                try:
                    data["tensor_batch"][key] = _convert_to_serializable(value)
                except Exception as e:
                    data["tensor_batch"][key] = f"<serialization error: {e}>"

        # Extract non-tensor batch
        if hasattr(batch, "non_tensor_batch") and batch.non_tensor_batch is not None:
            for key, value in batch.non_tensor_batch.items():
                try:
                    data["non_tensor_batch"][key] = _convert_to_serializable(value)
                except Exception as e:
                    data["non_tensor_batch"][key] = f"<serialization error: {e}>"

        # Extract meta info
        if hasattr(batch, "meta_info") and batch.meta_info is not None:
            for key, value in batch.meta_info.items():
                try:
                    data["meta_info"][key] = _convert_to_serializable(value)
                except Exception as e:
                    data["meta_info"][key] = f"<serialization error: {e}>"

        return data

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
