import json

from datasets import Dataset

from rllm.data.dataset import DatasetRegistry


def load_jsonl(file_path):
    """Load data from a jsonl file."""
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def prepare_text_pictionary_data():
    """
    Prepare the text pictionary dataset from local jsonl files.
    """
    train_path = "./resplit_train.jsonl"
    test_path = "./resplit_test.jsonl"

    # Load the datasets
    train_data = load_jsonl(train_path)
    test_data = load_jsonl(test_path)

    def preprocess_fn(example, idx):
        """
        Convert text pictionary format to the required dataset format.
        """
        answer = example["answer"]
        alternatives = example.get("alternatives", [])

        # Create the question prompt for text pictionary

        # Combine answer with alternatives for ground truth matching
        all_answers = [answer] + alternatives

        return {
            "question": "",
            "ground_truth": answer,
            "alternatives": alternatives,
            "all_answers": all_answers,
            "data_source": "text_pictionary",
        }

    # Convert to HuggingFace datasets and apply preprocessing
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    train_dataset = train_dataset.map(
        preprocess_fn, with_indices=True, remove_columns=train_dataset.column_names
    )
    test_dataset = test_dataset.map(
        preprocess_fn, with_indices=True, remove_columns=test_dataset.column_names
    )

    # Register datasets
    train_dataset = DatasetRegistry.register_dataset(
        "text_pictionary", train_dataset, "train"
    )
    test_dataset = DatasetRegistry.register_dataset(
        "text_pictionary", test_dataset, "test"
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    return train_dataset, test_dataset


if __name__ == "__main__":
    train_dataset, test_dataset = prepare_text_pictionary_data()
    print("Train dataset path:", train_dataset.get_data_path())
    print("Test dataset path:", test_dataset.get_data_path())

    # Print a sample
    print("\nSample train example:")
    print(train_dataset[0])
    print("\nSample test example:")
    print(test_dataset[0])
