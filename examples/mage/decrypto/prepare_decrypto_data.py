"""
Prepare decrypto dataset for rllm training.

This script generates decrypto game instances by sampling 4 keywords
from a word bank. It creates 100k training examples and 1k test examples.
"""

import json
import os
import sys

import numpy as np
from datasets import Dataset

# Add mage to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mage", "src"))

from rllm.data.dataset import DatasetRegistry

# Default keyword list path (from mage)
DEFAULT_KEYWORD_LIST_PATH = "/checkpoint/sage/shared/mage/data/decrypto/keyword_list.txt"


def load_word_bank(file_path: str = DEFAULT_KEYWORD_LIST_PATH) -> list[str]:
    """Load word bank from file."""
    with open(file_path) as f:
        return [word.strip() for word in f.readlines() if word.strip()]


def generate_decrypto_instances(
    word_bank: list[str],
    num_instances: int,
    seed: int = 42,
) -> list[dict]:
    """Generate decrypto game instances.

    Each instance contains 4 unique keywords sampled from the word bank.

    Args:
        word_bank: List of words to sample from.
        num_instances: Number of instances to generate.
        seed: Random seed for reproducibility.

    Returns:
        List of instance dictionaries with keywords.
    """
    rng = np.random.RandomState(seed)
    instances = []

    for i in range(num_instances):
        # Sample 4 unique keywords
        keywords = list(rng.choice(word_bank, 4, replace=False))
        instances.append({
            "keywords": keywords,
            "instance_id": i,
        })

    return instances


def prepare_decrypto_data(
    keyword_list_path: str = DEFAULT_KEYWORD_LIST_PATH,
    train_size: int = 100000,
    test_size: int = 1000,
    train_seed: int = 42,
    test_seed: int = 12345,
):
    """
    Prepare the decrypto dataset for rllm training.

    Args:
        keyword_list_path: Path to the keyword list file.
        train_size: Number of training instances (default 100k).
        test_size: Number of test instances (default 1k).
        train_seed: Random seed for training data.
        test_seed: Random seed for test data (different to avoid overlap).

    Returns:
        Tuple of (train_dataset, test_dataset).
    """
    print(f"Loading word bank from {keyword_list_path}")
    word_bank = load_word_bank(keyword_list_path)
    print(f"Loaded {len(word_bank)} words")

    print(f"Generating {train_size} training instances...")
    train_instances = generate_decrypto_instances(word_bank, train_size, seed=train_seed)

    print(f"Generating {test_size} test instances...")
    test_instances = generate_decrypto_instances(word_bank, test_size, seed=test_seed)

    def preprocess_fn(example, idx):
        """Convert decrypto instance to dataset format."""
        return {
            "keywords": example["keywords"],
            "data_source": "decrypto",
            "instance_id": example["instance_id"],
        }

    # Convert to HuggingFace datasets
    train_dataset = Dataset.from_list(train_instances)
    test_dataset = Dataset.from_list(test_instances)

    train_dataset = train_dataset.map(
        preprocess_fn, with_indices=True, remove_columns=train_dataset.column_names
    )
    test_dataset = test_dataset.map(
        preprocess_fn, with_indices=True, remove_columns=test_dataset.column_names
    )

    # Register datasets with rllm
    train_dataset = DatasetRegistry.register_dataset(
        "decrypto", train_dataset, "train"
    )
    test_dataset = DatasetRegistry.register_dataset(
        "decrypto", test_dataset, "test"
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    return train_dataset, test_dataset


def save_to_jsonl(instances: list[dict], output_path: str):
    """Save instances to JSONL file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        for instance in instances:
            f.write(json.dumps(instance) + "\n")
    print(f"Saved {len(instances)} instances to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare decrypto dataset")
    parser.add_argument(
        "--keyword_list_path",
        type=str,
        default=DEFAULT_KEYWORD_LIST_PATH,
        help="Path to keyword list file",
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=100000,
        help="Number of training instances",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=1000,
        help="Number of test instances",
    )
    parser.add_argument(
        "--save_jsonl",
        action="store_true",
        help="Also save to JSONL files",
    )
    args = parser.parse_args()

    train_dataset, test_dataset = prepare_decrypto_data(
        keyword_list_path=args.keyword_list_path,
        train_size=args.train_size,
        test_size=args.test_size,
    )

    print("Train dataset path:", train_dataset.get_data_path())
    print("Test dataset path:", test_dataset.get_data_path())

    # Print samples
    print("\nSample train example:")
    print(train_dataset[0])
    print("\nSample test example:")
    print(test_dataset[0])

    if args.save_jsonl:
        # Also save as JSONL for reference
        word_bank = load_word_bank(args.keyword_list_path)
        train_instances = generate_decrypto_instances(word_bank, args.train_size, seed=42)
        test_instances = generate_decrypto_instances(word_bank, args.test_size, seed=12345)
        save_to_jsonl(train_instances, "decrypto_train.jsonl")
        save_to_jsonl(test_instances, "decrypto_test.jsonl")
