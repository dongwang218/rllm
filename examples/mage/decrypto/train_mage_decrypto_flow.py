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
from omegaconf import DictConfig, OmegaConf

# Add mage and parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mage_workflow import DecryptoMageWorkflow

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer


# ============================================================================
# DEFAULT FIXED INTERCEPTOR CONFIGURATION
# These can be overridden via config: +mage.interceptor.endpoint=... +mage.interceptor.model=...
# ============================================================================
DEFAULT_INTERCEPTOR_CONFIG = {
    "endpoint": "http://h100-006-000:33203/4B/v1",
    "model": "/datasets/pretrained-llms/Qwen3-4B-Instruct-2507",
    "api_key": "EMPTY",
    "temperature": 1.0,
    "top_p": 1.0,
    "max_prompt_length": 16400,
    "max_response_length": 8192,
    "api_retries": 8,
}
# ============================================================================


def get_interceptor_config(config: DictConfig) -> dict:
    """Build interceptor config from hydra config, with defaults."""
    interceptor_config = DEFAULT_INTERCEPTOR_CONFIG.copy()

    # Override with config values if provided
    if OmegaConf.select(config, "mage.interceptor.endpoint"):
        interceptor_config["endpoint"] = config.mage.interceptor.endpoint
    if OmegaConf.select(config, "mage.interceptor.model"):
        interceptor_config["model"] = config.mage.interceptor.model

    return interceptor_config


class DecryptoWithFixedInterceptorWorkflow(DecryptoMageWorkflow):
    """Decrypto workflow with a fixed interceptor model.

    The interceptor uses an external OpenAI-compatible endpoint and is NOT trained.
    Only encoder and decoder are trained.

    Configuration is passed via interceptor_config parameter.
    """

    def __init__(self, interceptor_config: dict, **kwargs):
        super().__init__(
            fixed_interceptor_config=interceptor_config,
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

    # Build interceptor config from hydra config
    interceptor_config = get_interceptor_config(config)

    # Get optional trace db path for offline observation
    trace_db_path = OmegaConf.select(config, "mage.trace_db_path")

    print("=" * 60)
    print("Training Decrypto with FIXED interceptor")
    print(f"  Interceptor endpoint: {interceptor_config['endpoint']}")
    print(f"  Interceptor model: {interceptor_config['model']}")
    if trace_db_path:
        print(f"  Trace DB path: {trace_db_path}")
    print("  Only encoder and decoder will be trained.")
    print("=" * 60)

    trainer = AgentTrainer(
        workflow_class=DecryptoWithFixedInterceptorWorkflow,
        workflow_args={
            "max_turns": 5,
            "interceptor_config": interceptor_config,
            "trace_db_path": trace_db_path,
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
