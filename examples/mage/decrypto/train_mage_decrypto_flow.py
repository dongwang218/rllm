"""
Training script for Decrypto using mage's Arena integrated with rllm's AgentTrainer.

Decrypto is a 3-agent game:
- Encoder: Creates hints for secret codes
- Decoder: Guesses codes based on hints (team with encoder)
- Interceptor: Tries to guess codes (opposing team)

Rewards:
- Encoder and decoder: win = +1, tie = 0, lose = -1
- Interceptor: win = +1 (when encoder/decoder lose), tie = 0, lose = -1

This script supports training any combination of agents:
- Agents in train_agents list are trained using the rollout engine
- Agents NOT in train_agents use a fixed external endpoint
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
# DEFAULT FIXED ENDPOINT CONFIGURATION
# These can be overridden via config: +mage.fixed_endpoint.endpoint=... +mage.fixed_endpoint.model=...
# ============================================================================
DEFAULT_FIXED_ENDPOINT_CONFIG = {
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


def get_fixed_endpoint_config(config: DictConfig) -> dict:
    """Build fixed endpoint config from hydra config, with defaults."""
    endpoint_config = DEFAULT_FIXED_ENDPOINT_CONFIG.copy()

    # Override with config values if provided (new style)
    if OmegaConf.select(config, "mage.fixed_endpoint.endpoint"):
        endpoint_config["endpoint"] = config.mage.fixed_endpoint.endpoint
    if OmegaConf.select(config, "mage.fixed_endpoint.model"):
        endpoint_config["model"] = config.mage.fixed_endpoint.model

    # Legacy support: check for mage.interceptor.* keys
    if OmegaConf.select(config, "mage.interceptor.endpoint"):
        endpoint_config["endpoint"] = config.mage.interceptor.endpoint
    if OmegaConf.select(config, "mage.interceptor.model"):
        endpoint_config["model"] = config.mage.interceptor.model

    return endpoint_config


def get_train_agents(config: DictConfig) -> list[str]:
    """Get list of agents to train from config.

    Config format: +mage.train_agents="encoder,decoder" or +mage.train_agents="[encoder,decoder]"
    Default: ["encoder", "decoder"] (train encoder and decoder, fixed interceptor)
    """
    from omegaconf import ListConfig

    train_agents_str = OmegaConf.select(config, "mage.train_agents")

    if train_agents_str is None:
        # Default: train encoder and decoder
        return ["encoder", "decoder"]

    # Handle list format from config (including OmegaConf ListConfig)
    if isinstance(train_agents_str, (list, tuple, ListConfig)):
        return list(train_agents_str)

    # Handle string format: "encoder,decoder" or "[encoder,decoder]"
    train_agents_str = str(train_agents_str).strip()
    if train_agents_str.startswith("[") and train_agents_str.endswith("]"):
        train_agents_str = train_agents_str[1:-1]

    return [a.strip() for a in train_agents_str.split(",") if a.strip()]


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config: DictConfig):
    # Load decrypto dataset
    train_dataset = DatasetRegistry.load_dataset("decrypto", "train")
    test_dataset = DatasetRegistry.load_dataset("decrypto", "test")

    if train_dataset is None or test_dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_decrypto_data import prepare_decrypto_data

        train_dataset, test_dataset = prepare_decrypto_data()

    # Build config from hydra config
    fixed_endpoint_config = get_fixed_endpoint_config(config)
    train_agents = get_train_agents(config)

    # Get optional trace db path for offline observation
    trace_db_path = OmegaConf.select(config, "mage.trace_db_path")

    # Determine which agents use fixed endpoint
    all_agents = {"encoder", "decoder", "interceptor"}
    fixed_agents = all_agents - set(train_agents)

    print("=" * 60)
    print("Training Decrypto")
    print(f"  Training agents: {train_agents}")
    if fixed_agents:
        print(f"  Fixed agents: {list(fixed_agents)}")
        print(f"  Fixed endpoint: {fixed_endpoint_config['endpoint']}")
        print(f"  Fixed model: {fixed_endpoint_config['model']}")
    if trace_db_path:
        print(f"  Trace DB path: {trace_db_path}")
    print("=" * 60)

    trainer = AgentTrainer(
        workflow_class=DecryptoMageWorkflow,
        workflow_args={
            "max_turns": 5,
            "train_agents": train_agents,
            "fixed_endpoint_config": fixed_endpoint_config if fixed_agents else None,
            "trace_db_path": trace_db_path,
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
