"""
Training script for Decrypto using mage's Arena integrated with rllm's AgentTrainer.

Decrypto is a 3-agent game:
- Encoder: Creates hints for secret codes
- Decoder: Guesses codes based on hints (team with encoder)
- Interceptor: Tries to guess codes (opposing team)

Rewards:
- Encoder and decoder: win = +1, tie = 0, lose = -1
- Interceptor: win = +1 (when encoder/decoder lose), tie = 0, lose = -1

This script trains encoder/decoder with a FIXED interceptor model.
The interceptor uses an external OpenAI-compatible endpoint and is NOT trained.
"""

import os
import sys

import hydra
from omegaconf import DictConfig

# Add mage and parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mage", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mage_workflow import DecryptoMageWorkflow

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer


# ============================================================================
# HARDCODED FIXED INTERCEPTOR CONFIGURATION
# ============================================================================
FIXED_INTERCEPTOR_CONFIG = {
    "endpoint": "http://h100-006-000:33203/4B/v1",
    "model": "/datasets/pretrained-llms/Qwen3-4B-Instruct-2507",
    "api_key": "EMPTY",
    "temperature": 1.0,
    "top_p": 1.0,
    "max_prompt_length": 10240,
    "max_response_length": 3072,
    "api_retries": 5,
}
# ============================================================================


class DecryptoWithFixedInterceptorWorkflow(DecryptoMageWorkflow):
    """Decrypto workflow with a fixed interceptor model.

    The interceptor uses an external OpenAI-compatible endpoint and is NOT trained.
    Only encoder and decoder are trained.

    Configuration is hardcoded as class constants.
    """

    def __init__(self, **kwargs):
        super().__init__(
            fixed_interceptor_config=FIXED_INTERCEPTOR_CONFIG,
            train_interceptor=False,
            **kwargs,
        )


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config: DictConfig):
    # Load decrypto dataset
    train_dataset = DatasetRegistry.load_dataset("decrypto", "train")
    test_dataset = DatasetRegistry.load_dataset("decrypto", "test")

    if train_dataset is None or test_dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_decrypto_data import prepare_decrypto_data

        train_dataset, test_dataset = prepare_decrypto_data()

    print("=" * 60)
    print("Training Decrypto with FIXED interceptor")
    print(f"  Interceptor config: {FIXED_INTERCEPTOR_CONFIG}")
    print("  Only encoder and decoder will be trained.")
    print("=" * 60)

    trainer = AgentTrainer(
        workflow_class=DecryptoWithFixedInterceptorWorkflow,
        workflow_args={
            "max_turns": 5,
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
