"""
Training script for Text Pictionary using mage's Arena integrated with rllm's AgentTrainer.
"""

import os
import sys

import hydra

# Add mage and parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mage", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mage_workflow import TextPictionaryMageWorkflow

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    # Load text pictionary dataset
    train_dataset = DatasetRegistry.load_dataset("text_pictionary", "train")
    test_dataset = DatasetRegistry.load_dataset("text_pictionary", "test")

    if train_dataset is None or test_dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_text_pictionary_data import prepare_text_pictionary_data

        train_dataset, test_dataset = prepare_text_pictionary_data()

    trainer = AgentTrainer(
        workflow_class=TextPictionaryMageWorkflow,
        workflow_args={
            "max_cycles": 5,  # Maximum number of turns in the game
            "max_words_per_clue": 5,  # Maximum words per clue for describer
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
