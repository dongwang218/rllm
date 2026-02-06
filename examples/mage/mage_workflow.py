"""
MageWorkflow: A workflow that integrates mage's Arena with rllm's RolloutEngine.

This workflow allows mage games (Text Pictionary, Deal or No Deal, etc.) to be
trained using rllm's RL infrastructure while reusing mage's game environments
and agent implementations.
"""

import atexit
import json
import os
import time
from copy import deepcopy
from typing import Any

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.workflows.workflow import TerminationEvent, TerminationReason, Workflow

# Import mage components - these will be available via the mage symlink
import sys

from rllm_client import RllmLMClient
from mage.arenas.arena import Arena, ArenaConfig
from mage.envs.common.forkable_env import PZEnvConfig


# Global registry of tracers to flush on exit
_TRACERS_TO_FLUSH: list = []


def _flush_all_tracers():
    """Flush all registered tracers on exit."""
    for tracer in _TRACERS_TO_FLUSH:
        try:
            # Try to flush, but catch shutdown-related errors gracefully
            tracer.flush(timeout=30.0)
        except RuntimeError as e:
            # Expected during interpreter shutdown - executor already closed
            if "cannot schedule new futures" in str(e) or "shutdown" in str(e).lower():
                pass  # Silently ignore - traces in queue may be lost
            else:
                print(f"[MageWorkflow] Warning: Failed to flush tracer: {e}")
        except Exception as e:
            print(f"[MageWorkflow] Warning: Failed to flush tracer: {e}")


atexit.register(_flush_all_tracers)


class MageWorkflow(Workflow):
    """Workflow that wraps mage Arena for use with rllm's training pipeline.

    This workflow:
    1. Creates mage agents with RllmLMClient (backed by rllm's RolloutEngine)
    2. Runs the mage Arena rollout (reusing existing mage infrastructure)
    3. Converts the mage rollout results to rllm Episode/Trajectory format
    4. Optionally stores trajectories to SQLite for offline observation
    """

    def __init__(
        self,
        env_config: PZEnvConfig,
        agent_collection_cls,
        agent_config_cls,
        sys_prompt_ids: dict[str, str],
        agent_rollout_engines: dict[str, Any] | None = None,
        trace_db_path: str | None = None,
        **kwargs,
    ):
        """Initialize the MageWorkflow.

        Args:
            env_config: The mage PZEnvConfig for the environment.
            agent_collection_cls: The mage AgentCollection class.
            agent_config_cls: The mage AgentConfig class.
            sys_prompt_ids: Dict mapping agent names to their system prompt IDs.
            agent_rollout_engines: Optional dict mapping agent names to specific rollout engines.
                If None or agent not in dict, uses the default rollout_engine.
            trace_db_path: Optional path to SQLite database for storing trajectories.
                If provided, episodes will be stored for offline observation.
            **kwargs: Additional arguments passed to the parent Workflow.
        """
        super().__init__(**kwargs)

        self.env_config = env_config
        self.agent_collection_cls = agent_collection_cls
        self.agent_config_cls = agent_config_cls
        self.sys_prompt_ids = sys_prompt_ids
        self.agent_rollout_engines = agent_rollout_engines or {}
        self.trace_db_path = trace_db_path

        # Lazy-initialized tracer for storing trajectories
        self._tracer = None

        # Step tracking for trace metadata
        self._current_epoch = 0
        self._current_step = 0
        self._episode_count = 0

        # These will be set during reset
        self._arena = None
        self._lm_clients = {}

    def set_training_step(self, epoch: int, step: int) -> None:
        """Set the current training epoch and step for trace metadata.

        Args:
            epoch: Current training epoch.
            step: Current training step within the epoch.
        """
        self._current_epoch = epoch
        self._current_step = step

    def flush_traces(self, timeout: float = 30.0) -> bool:
        """Flush all pending traces to the database.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            True if flush succeeded, False otherwise.
        """
        if self._tracer is not None:
            return self._tracer.flush(timeout=timeout)
        return True

    def _get_rollout_engine_for_agent(self, agent_name: str):
        """Get the appropriate rollout engine for an agent.

        Args:
            agent_name: Name of the agent.

        Returns:
            The rollout engine to use for this agent.
        """
        return self.agent_rollout_engines.get(agent_name, self.rollout_engine)

    def _get_tracer(self):
        """Lazy-initialize and return the SQLite tracer for storing trajectories."""
        if self._tracer is None and self.trace_db_path:
            from rllm.sdk.tracers.sqlite import SqliteTracer
            self._tracer = SqliteTracer(db_path=self.trace_db_path, namespace="mage")
            # Register for flushing on exit
            _TRACERS_TO_FLUSH.append(self._tracer)
        return self._tracer

    def _store_episode_to_db(self, episode: Episode, mage_result: dict) -> None:
        """Store episode and trajectory data to SQLite for offline observation.

        Args:
            episode: The rllm Episode object.
            mage_result: The raw mage result dict (contains full game state).
        """
        tracer = self._get_tracer()
        if tracer is None:
            return

        # Increment episode count
        self._episode_count += 1

        # Build a comprehensive trace of the episode
        episode_data = {
            "episode_id": episode.id,
            "task": episode.task,
            "is_correct": episode.is_correct,
            "termination_reason": episode.termination_reason.value if episode.termination_reason else None,
            "metrics": episode.metrics,
            "trajectories": [],
        }

        # Add trajectory data for each agent
        for traj in episode.trajectories:
            traj_data = {
                "agent_name": traj.name,
                "reward": traj.reward,
                "steps": [],
            }
            for step in traj.steps:
                step_data = {
                    "chat_completions": step.chat_completions,
                    "action": step.action,
                    "thought": step.thought,
                    "observation": step.observation,
                    "reward": step.reward,
                    "done": step.done,
                }
                traj_data["steps"].append(step_data)
            episode_data["trajectories"].append(traj_data)

        # Also include raw mage rounds for detailed debugging
        episode_data["mage_rounds"] = mage_result.get("rounds", [])

        # Map termination reason to finish_reason
        termination_to_finish = {
            TerminationReason.ENV_DONE: "stop",
            TerminationReason.MAX_TURNS_EXCEEDED: "length",
            TerminationReason.MAX_PROMPT_LENGTH_EXCEEDED: "length",
            TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED: "length",
            TerminationReason.TIMEOUT: "stop",
            TerminationReason.ERROR: "stop",
            TerminationReason.UNKNOWN: "stop",
        }
        finish_reason = termination_to_finish.get(episode.termination_reason, "stop")

        # Get model name from rollout engine if available
        model_name = getattr(self.rollout_engine, "model", "unknown") if self.rollout_engine else "unknown"

        # Wrap data in OpenAI-compatible format for SqliteTracer
        # Following the format from OpenAIEngine responses
        input_payload = {"messages": [{"role": "user", "content": json.dumps(episode.task)}]}
        output_payload = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": json.dumps(episode_data),
                },
                "finish_reason": finish_reason,
                "index": 0,
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "model": model_name,
        }

        # Log as a trace
        tracer.log_llm_call(
            name="mage_episode",
            input=input_payload,
            output=output_payload,
            model=model_name,
            latency_ms=0,
            tokens={"prompt": 0, "completion": 0, "total": 0},
            session_name=episode.id,
            metadata={
                "game_type": self.__class__.__name__,
                "is_correct": episode.is_correct,
                "reward": episode.metrics.get("reward", 0.0) if episode.metrics else 0.0,
                "termination_reason": episode.termination_reason.value if episode.termination_reason else None,
                "epoch": self._current_epoch,
                "step": self._current_step,
                "episode_count": self._episode_count,
            },
            session_uids=[episode.id],
        )

    def _create_agent_config_kwargs(self, agent_name: str, sys_prompt_id: str) -> dict:
        """Create kwargs for agent config creation.

        Override this in subclasses to provide additional agent-specific parameters.

        Args:
            agent_name: Name of the agent.
            sys_prompt_id: System prompt ID for the agent.

        Returns:
            Dict of kwargs to pass to agent_config_cls constructor.
        """
        return {
            "lm_client": self._lm_clients[agent_name],
            "sys_prompt_id": sys_prompt_id,
        }

    def reset(self, task: dict | None = None, uid: str | None = None):
        """Reset the workflow for a new episode."""
        super().reset(task, uid)

        # Create LM clients for each agent using the appropriate rollout engine
        self._lm_clients = {}
        for agent_name in self.sys_prompt_ids.keys():
            engine = self._get_rollout_engine_for_agent(agent_name)
            self._lm_clients[agent_name] = RllmLMClient(
                rollout_engine=engine,
                role_name=agent_name,
                application_id=uid or "",
            )
            self._lm_clients[agent_name].reset()

        # Create agent configs using our RllmLMClient
        agent_configs = {}
        for agent_name, sys_prompt_id in self.sys_prompt_ids.items():
            config_kwargs = self._create_agent_config_kwargs(agent_name, sys_prompt_id)
            agent_configs[agent_name] = self.agent_config_cls(**config_kwargs)

        # Create agent collection
        agents_collection = self.agent_collection_cls(**agent_configs)

        # Create arena config and arena
        arena_config = ArenaConfig(
            env_config=self.env_config,
            agents_config=agents_collection,
        )
        self._arena = arena_config.init_arena()

    def _build_trajectories_from_rounds(
        self, rounds: list, agent_traces: dict, task: dict
    ) -> dict[str, Trajectory]:
        """Build trajectories from mage rounds.

        This is the common trajectory building logic shared by all workflows.

        Args:
            rounds: List of round information from mage result.
            agent_traces: Agent traces from mage result.
            task: Task dictionary.

        Returns:
            Dict mapping agent names to their trajectories.
        """
        # Create trajectories for each agent
        trajectories = {}
        for agent_name in self.sys_prompt_ids.keys():
            trajectories[agent_name] = Trajectory(name=agent_name, task=task)

        # Track per-agent step counts
        agent_step_counts = {name: 0 for name in self.sys_prompt_ids.keys()}

        # Process each round to build trajectories
        for round_info in rounds:
            agent_name = round_info["agent"]
            observation = round_info["raw_observation"]
            action = round_info["final_action"]
            env_state = round_info["env_state_before_action"]

            agent_trace = agent_traces.get(agent_name, {})
            lm_call_history = agent_trace.get("lm_call_history", [])

            agent_step_idx = agent_step_counts[agent_name]
            if agent_step_idx < len(lm_call_history):
                lm_call = lm_call_history[agent_step_idx]
                data = lm_call.get("data", {})
                response = lm_call.get("response", {})

                chat_completions = data.get("messages", [])

                lm_client = self._lm_clients.get(agent_name)
                model_output = lm_client.get_model_output(agent_step_idx) if lm_client else None

                if model_output:
                    action_content = model_output.content
                    thought = model_output.reasoning or ""
                else:
                    model_response = response.get("content", "")
                    action_content = model_response
                    thought = ""

                if chat_completions and (not chat_completions[-1].get("role") == "assistant"):
                    chat_completions = chat_completions + [
                        {"role": "assistant", "content": action_content, "reasoning": thought}
                    ]

                step = Step(
                    chat_completions=chat_completions,
                    model_response="",
                    action=action_content,
                    thought=thought,
                    model_output=model_output,
                    observation=observation,
                    reward=0.0,  # Will be updated later
                    done=False,
                    info=env_state.get("info", {}),
                )
                trajectories[agent_name].steps.append(step)

            agent_step_counts[agent_name] += 1

        return trajectories

    def _build_partial_trajectories_from_clients(self, task: dict) -> list[Trajectory]:
        """Build partial trajectories from stored model outputs when termination occurs early.

        This method is used when a TerminationEvent is raised (e.g., MAX_PROMPT_LENGTH_EXCEEDED,
        MAX_RESPONSE_LENGTH_EXCEEDED) to preserve the partial trajectory data for logging.

        Args:
            task: Task dictionary.

        Returns:
            List of Trajectory objects with partial data from each agent's LM client.
        """
        trajectories = []

        for agent_name, lm_client in self._lm_clients.items():
            traj = Trajectory(name=agent_name, task=task)
            model_outputs = lm_client.get_all_model_outputs()

            for model_output in model_outputs:
                if model_output is None:
                    continue

                # Build step from model output
                # Note: We don't have full chat_completions or observation from mage,
                # but we can still preserve the model output for training
                action_content = model_output.content if hasattr(model_output, "content") else ""
                thought = model_output.reasoning if hasattr(model_output, "reasoning") else ""

                step = Step(
                    chat_completions=[],  # Not available without mage rounds
                    model_response="",
                    action=action_content,
                    thought=thought,
                    model_output=model_output,
                    observation="",  # Not available without mage rounds
                    reward=0.0,
                    done=False,
                    info={},
                )
                traj.steps.append(step)

            # Mark last step as done if there are any steps
            if traj.steps:
                traj.steps[-1].done = True

            trajectories.append(traj)

        return trajectories

    def _compute_agent_rewards(self, metrics: dict, env_reward: float) -> dict[str, float]:
        """Compute per-agent rewards from environment reward.

        Override this in subclasses for custom reward structures.

        Args:
            metrics: Metrics dictionary from mage result.
            env_reward: The base reward from the environment.

        Returns:
            Dict mapping agent names to their final rewards.
        """
        # Default: all agents get the same reward
        return {agent_name: env_reward for agent_name in self.sys_prompt_ids.keys()}

    def _get_env_additional_args(self, task: dict) -> dict:
        """Extract environment additional arguments from task.

        Override this in subclasses for different environment argument formats.

        Args:
            task: Task dictionary.

        Returns:
            Dict of additional arguments to pass to the environment.
        """
        return {
            "answer": task.get("ground_truth", ""),
            "alternatives": task.get("alternatives", []),
        }

    def _convert_mage_result_to_episode(self, mage_result: dict, task: dict, uid: str) -> Episode:
        """Convert mage rollout result to rllm Episode format.

        Args:
            mage_result: The rollout result from mage Arena.
            task: The task dictionary.
            uid: Unique identifier for this rollout.

        Returns:
            Episode: The converted episode with trajectories.
        """
        rounds = mage_result.get("rounds", [])
        agent_traces = mage_result.get("agent_traces", {})
        metrics = mage_result.get("metrics", {})
        env_reward = metrics.get("reward", 0.0)

        # Build trajectories from rounds (common logic)
        trajectories = self._build_trajectories_from_rounds(rounds, agent_traces, task)

        # Determine termination reason
        if rounds:
            last_round = rounds[-1]
            if "env_final_state" in last_round:
                final_state = last_round["env_final_state"]
                env_reward = final_state.get("reward", env_reward)
                termination = final_state.get("termination", False)
                truncation = final_state.get("truncation", False)
                final_info = final_state.get("info", {})

                if termination:
                    reason = final_info.get("reason", "")
                    if "guessed correctly" in reason or "leaked" in reason:
                        termination_reason = TerminationReason.ENV_DONE
                    else:
                        termination_reason = TerminationReason.ENV_DONE
                elif truncation:
                    termination_reason = TerminationReason.MAX_TURNS_EXCEEDED
                else:
                    termination_reason = TerminationReason.UNKNOWN
            else:
                termination_reason = TerminationReason.MAX_TURNS_EXCEEDED
        else:
            termination_reason = TerminationReason.UNKNOWN

        # Compute per-agent rewards (customizable)
        agent_rewards = self._compute_agent_rewards(metrics, env_reward)

        # Assign rewards to trajectories
        for agent_name, traj in trajectories.items():
            agent_reward = agent_rewards.get(agent_name, 0.0)
            if traj.steps:
                traj.steps[-1].reward = agent_reward
                traj.steps[-1].done = True
            traj.reward = agent_reward

        # Build the episode
        episode = Episode(
            id=uid,
            task=task,
            trajectories=list(trajectories.values()),
            termination_reason=termination_reason,
            metrics=metrics,
        )

        # Set is_correct based on reward
        episode.is_correct = env_reward > 0

        return episode

    async def run(self, task: dict, uid: str, **kwargs) -> Episode | None:
        """Execute the mage game using Arena and convert results to rllm Episode format.

        Args:
            task: Task dictionary containing game configuration.
            uid: Unique identifier for this rollout.
            **kwargs: Additional arguments.

        Returns:
            Episode: The episode with trajectories for all agents.
        """
        self.reset(task=task, uid=uid)

        # Extract environment arguments from task (customizable)
        env_additional_args = self._get_env_additional_args(task)

        try:
            # Run the mage Arena rollout
            mage_results = await self._arena.multiagent_rollout(
                env_additional_args=env_additional_args,
                expand_size=1,
                metadata={"task_id": uid, "data_source": task.get("data_source", "")},
            )

            # Convert the mage result to rllm Episode format
            mage_result = mage_results[0]
            episode = self._convert_mage_result_to_episode(mage_result, task, uid)

        except TerminationEvent as e:
            # Handle TerminationEvent (e.g., MAX_PROMPT_LENGTH_EXCEEDED, MAX_RESPONSE_LENGTH_EXCEEDED)
            # Build partial trajectories from stored model outputs to preserve data for logging
            partial_trajectories = self._build_partial_trajectories_from_clients(task)

            # Create an episode with the termination reason and partial trajectories
            episode = Episode(
                id=uid,
                task=task,
                trajectories=partial_trajectories,
                termination_reason=e.reason,
                metrics={"reward": 0.0, "terminated_early": True},
            )
            mage_result = {"partial": True, "termination_reason": e.reason.value}

        # Store episode to SQLite for offline observation (if trace_db_path is set)
        self._store_episode_to_db(episode, mage_result)

        return episode


class TextPictionaryMageWorkflow(MageWorkflow):
    """Convenience workflow specifically for Text Pictionary game."""

    def __init__(self, max_cycles: int = 5, max_words_per_clue: int = 5, **kwargs):
        # Import mage text pictionary components
        from mage.envs.text_pictionary.text_pictionary import raw_env
        from mage.agents.text_pictionary_agent import AgentCollection, AgentConfig
        from mage.envs.common.forkable_env import PZEnvConfig

        # PZEnvConfig takes cls_or_func and **kwargs
        # The env_additional_args (answer, alternatives) will be passed at runtime
        env_config = PZEnvConfig(
            cls_or_func=raw_env,
            max_cycles=max_cycles,
            max_words_per_clue=max_words_per_clue,
        )

        super().__init__(
            env_config=env_config,
            agent_collection_cls=AgentCollection,
            agent_config_cls=AgentConfig,
            sys_prompt_ids={
                "describer": "text_pictionary_describer_v0",
                "guesser": "text_pictionary_guesser_v0",
            },
            **kwargs,
        )


class DecryptoMageWorkflow(MageWorkflow):
    """Workflow specifically for Decrypto game.

    Decrypto has 3 agents:
    - encoder: Creates hints for the secret code (team with decoder)
    - decoder: Guesses the code based on hints (team with encoder)
    - interceptor: Tries to guess the code (opposing team)

    Rewards:
    - encoder and decoder: win = 1, lose = 0
    - interceptor: win = 1 (when encoder/decoder lose), lose = 0

    This workflow supports:
    - Training any combination of agents (encoder, decoder, interceptor)
    - Fixed agents using an external OpenAI-compatible endpoint (not trained)
    """

    # Class variable to track if we've logged the fixed engine creation
    _fixed_engine_logged = set()

    def __init__(
        self,
        max_turns: int = 5,
        prompt_library: str = "decrypto.json",
        train_agents: list[str] | None = None,
        fixed_endpoint_config: dict | None = None,
        # Legacy parameters for backwards compatibility
        interceptor_rollout_engine=None,
        fixed_interceptor_config: dict | None = None,
        train_interceptor: bool = True,
        **kwargs,
    ):
        """Initialize DecryptoMageWorkflow.

        Args:
            max_turns: Maximum number of turns in the game (default 5).
            prompt_library: Name of the prompt library file for decrypto.
            train_agents: List of agent names to train, e.g. ["encoder", "decoder"].
                Agents not in this list use the fixed endpoint. If None, defaults to
                all agents or uses legacy train_interceptor logic.
            fixed_endpoint_config: Config dict for fixed endpoint used by non-trained agents.
                Keys:
                - endpoint: str, e.g. "http://localhost:8000/v1"
                - model: str, model name/path
                - api_key: str, default "EMPTY"
                - temperature: float, default 0.6
                - top_p: float, default 0.95
                - max_prompt_length: int, default 10240
                - max_response_length: int, default 3072
                - api_retries: int, default 5
            interceptor_rollout_engine: (Legacy) Optional separate rollout engine for interceptor.
            fixed_interceptor_config: (Legacy) Config dict for fixed interceptor endpoint.
            train_interceptor: (Legacy) Whether to include interceptor in training.
            **kwargs: Additional arguments passed to parent.
        """
        from mage.envs.decrypto_v0 import raw_env
        from mage.agents.decrypto_agent import AgentCollection, AgentConfig
        from mage.envs.common.forkable_env import PZEnvConfig

        self.prompt_library = prompt_library
        self.turn_prompt_ids = {
            "encoder": "decrypto_encoder_turn_v0",
            "decoder": "decrypto_decoder_turn_v0",
            "interceptor": "decrypto_interceptor_turn_v0",
        }

        # All available agents in decrypto
        all_agents = ["encoder", "decoder", "interceptor"]

        # Handle train_agents parameter
        if train_agents is not None:
            self.train_agents = set(train_agents)
        elif not train_interceptor:
            # Legacy: train_interceptor=False means train encoder and decoder only
            self.train_agents = {"encoder", "decoder"}
        else:
            # Default: train all agents
            self.train_agents = set(all_agents)

        # Handle fixed endpoint config (new style takes precedence)
        if fixed_endpoint_config is not None:
            self._fixed_endpoint_config = fixed_endpoint_config
        elif fixed_interceptor_config is not None:
            # Legacy: use fixed_interceptor_config
            self._fixed_endpoint_config = fixed_interceptor_config
        else:
            self._fixed_endpoint_config = None

        # Legacy compatibility
        self.train_interceptor = "interceptor" in self.train_agents

        # Build agent_rollout_engines dict for parent class
        agent_rollout_engines = {}
        if interceptor_rollout_engine is not None:
            agent_rollout_engines["interceptor"] = interceptor_rollout_engine
        # Note: fixed engines are created lazily in _get_rollout_engine_for_agent

        env_config = PZEnvConfig(
            cls_or_func=raw_env,
            max_turns=max_turns,
        )

        super().__init__(
            env_config=env_config,
            agent_collection_cls=AgentCollection,
            agent_config_cls=AgentConfig,
            sys_prompt_ids={
                "encoder": "decrypto_encoder_zero_shot_v0",
                "decoder": "decrypto_decoder_v0",
                "interceptor": "decrypto_interceptor_v0",
            },
            agent_rollout_engines=agent_rollout_engines,
            **kwargs,
        )

    def _get_rollout_engine_for_agent(self, agent_name: str):
        """Get the appropriate rollout engine for an agent.

        Overrides parent to lazily create fixed endpoint engines for agents
        not in train_agents. This is necessary because OpenAIEngine with
        AsyncOpenAI client doesn't survive Ray pickling - we must create it
        fresh in each worker.
        """
        # Check if we need to lazily create a fixed endpoint engine
        if agent_name not in self.train_agents and self._fixed_endpoint_config is not None:
            if agent_name not in self.agent_rollout_engines:
                # Create the engine lazily (first time in this worker)
                from transformers import AutoTokenizer
                from rllm.engine.rollout.openai_engine import OpenAIEngine

                config = self._fixed_endpoint_config
                tokenizer = AutoTokenizer.from_pretrained(config["model"])
                fixed_engine = OpenAIEngine(
                    model=config["model"],
                    tokenizer=tokenizer,
                    base_url=config["endpoint"],
                    api_key=config.get("api_key", "EMPTY"),
                    api_retries=config.get("api_retries", 5),
                    max_prompt_length=config.get("max_prompt_length", 10240),
                    max_response_length=config.get("max_response_length", 3072),
                    sampling_params={
                        "temperature": config.get("temperature", 0.6),
                        "top_p": config.get("top_p", 0.95),
                    },
                )
                self.agent_rollout_engines[agent_name] = fixed_engine
                if agent_name not in DecryptoMageWorkflow._fixed_engine_logged:
                    print(f"[DecryptoMageWorkflow] Created fixed OpenAIEngine for {agent_name}: {config['endpoint']}")
                    DecryptoMageWorkflow._fixed_engine_logged.add(agent_name)

        return super()._get_rollout_engine_for_agent(agent_name)

    def _create_agent_config_kwargs(self, agent_name: str, sys_prompt_id: str) -> dict:
        """Override to add decrypto-specific agent config parameters."""
        kwargs = super()._create_agent_config_kwargs(agent_name, sys_prompt_id)
        kwargs.update({
            "prompt_library": self.prompt_library,
            "turn_prompt_id": self.turn_prompt_ids[agent_name],
        })
        return kwargs

    def _get_env_additional_args(self, task: dict) -> dict:
        """Override to use keywords format for decrypto."""
        return {
            "keywords": task.get("keywords", []),
        }

    def _compute_agent_rewards(self, metrics: dict, env_reward: float) -> dict[str, float]:
        """Override to implement team-based rewards.

        Encoder/decoder share rewards, interceptor gets opposite.
        Win = +1, Tie = 0, Lose = -1.
        """
        if env_reward > 0:
            # Encoder/decoder won
            return {
                "encoder": 1.0,
                "decoder": 1.0,
                "interceptor": -1.0,
            }
        elif env_reward < 0:
            # Interceptor won
            return {
                "encoder": -1.0,
                "decoder": -1.0,
                "interceptor": 1.0,
            }
        else:
            # Tie/draw
            return {
                "encoder": 0.0,
                "decoder": 0.0,
                "interceptor": 0.0,
            }

    def _build_trajectories_from_rounds(
        self, rounds: list, agent_traces: dict, task: dict
    ) -> dict[str, Trajectory]:
        """Override to exclude non-trained agents from training trajectories."""
        # Build all trajectories using parent method
        trajectories = super()._build_trajectories_from_rounds(rounds, agent_traces, task)

        # Remove trajectories for agents not being trained
        agents_to_remove = [name for name in trajectories if name not in self.train_agents]
        for agent_name in agents_to_remove:
            del trajectories[agent_name]

        return trajectories

    def _convert_mage_result_to_episode(self, mage_result: dict, task: dict, uid: str) -> Episode:
        """Override to set is_correct based on which agents are being trained.

        When training only the interceptor, is_correct should be True when the
        interceptor wins (env_reward < 0 from encoder/decoder perspective).
        """
        episode = super()._convert_mage_result_to_episode(mage_result, task, uid)

        # Determine is_correct based on trained agents' perspective
        if self.train_agents == {"interceptor"}:
            # Training only interceptor: success = interceptor wins = env_reward < 0
            env_reward = episode.metrics.get("reward", 0.0) if episode.metrics else 0.0
            episode.is_correct = env_reward < 0
            # Also invert the reward metric so validation logs show interceptor's perspective
            episode.metrics["reward"] = -env_reward
        elif "interceptor" not in self.train_agents:
            # Training only encoder/decoder: success = encoder/decoder wins = env_reward > 0
            # This is the default behavior, no change needed
            pass
        else:
            # Training mixed agents: use default (encoder/decoder perspective)
            pass

        return episode
