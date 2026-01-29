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
FIXED_INTERCEPTOR_ENDPOINT = "http://h100-246-049:58821/8B/v1"
FIXED_INTERCEPTOR_MODEL = "/datasets/pretrained-llms/Llama-3.1-8B-Instruct"
FIXED_INTERCEPTOR_API_KEY = "EMPTY"
FIXED_INTERCEPTOR_TEMPERATURE = 0.6
FIXED_INTERCEPTOR_TOP_P = 0.95
# ============================================================================


class DecryptoWithFixedInterceptorWorkflow(DecryptoMageWorkflow):
    """Decrypto workflow with a fixed interceptor model.

    The interceptor uses an external OpenAI-compatible endpoint and is NOT trained.
    Only encoder and decoder are trained.

    Configuration is hardcoded as class constants.
    """

    def __init__(self, **kwargs):
        super().__init__(
            fixed_interceptor_endpoint=FIXED_INTERCEPTOR_ENDPOINT,
            fixed_interceptor_model=FIXED_INTERCEPTOR_MODEL,
            fixed_interceptor_api_key=FIXED_INTERCEPTOR_API_KEY,
            fixed_interceptor_temperature=FIXED_INTERCEPTOR_TEMPERATURE,
            fixed_interceptor_top_p=FIXED_INTERCEPTOR_TOP_P,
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
    print(f"  Interceptor endpoint: {FIXED_INTERCEPTOR_ENDPOINT}")
    print(f"  Interceptor model: {FIXED_INTERCEPTOR_MODEL}")
    print(f"  Interceptor temperature: {FIXED_INTERCEPTOR_TEMPERATURE}")
    print(f"  Interceptor top_p: {FIXED_INTERCEPTOR_TOP_P}")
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
