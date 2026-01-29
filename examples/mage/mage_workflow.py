"""
MageWorkflow: A workflow that integrates mage's Arena with rllm's RolloutEngine.

This workflow allows mage games (Text Pictionary, Deal or No Deal, etc.) to be
trained using rllm's RL infrastructure while reusing mage's game environments
and agent implementations.
"""

from copy import deepcopy
from typing import Any

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.workflows.workflow import TerminationEvent, TerminationReason, Workflow

# Import mage components - these will be available via the mage symlink
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mage", "src"))

from mage.agents.lm_clients.rllm_client import RllmLMClient
from mage.arenas.arena import Arena, ArenaConfig
from mage.envs.common.forkable_env import PZEnvConfig


class MageWorkflow(Workflow):
    """Workflow that wraps mage Arena for use with rllm's training pipeline.

    This workflow:
    1. Creates mage agents with RllmLMClient (backed by rllm's RolloutEngine)
    2. Runs the mage Arena rollout (reusing existing mage infrastructure)
    3. Converts the mage rollout results to rllm Episode/Trajectory format
    """

    def __init__(
        self,
        env_config: PZEnvConfig,
        agent_collection_cls,
        agent_config_cls,
        sys_prompt_ids: dict[str, str],
        **kwargs,
    ):
        """Initialize the MageWorkflow.

        Args:
            env_config: The mage PZEnvConfig for the environment.
            agent_collection_cls: The mage AgentCollection class.
            agent_config_cls: The mage AgentConfig class.
            sys_prompt_ids: Dict mapping agent names to their system prompt IDs.
            **kwargs: Additional arguments passed to the parent Workflow.
        """
        super().__init__(**kwargs)

        self.env_config = env_config
        self.agent_collection_cls = agent_collection_cls
        self.agent_config_cls = agent_config_cls
        self.sys_prompt_ids = sys_prompt_ids

        # These will be set during reset
        self._arena = None
        self._lm_clients = {}

    def reset(self, task: dict | None = None, uid: str | None = None):
        """Reset the workflow for a new episode."""
        super().reset(task, uid)

        # Create LM clients for each agent using the rllm RolloutEngine
        self._lm_clients = {}
        for agent_name in self.sys_prompt_ids.keys():
            self._lm_clients[agent_name] = RllmLMClient(
                rollout_engine=self.rollout_engine,
                role_name=agent_name,
                application_id=uid or "",
            )
            # Ensure model_outputs is reset
            self._lm_clients[agent_name].reset()

        # Create agent configs using our RllmLMClient
        agent_configs = {}
        for agent_name, sys_prompt_id in self.sys_prompt_ids.items():
            agent_configs[agent_name] = self.agent_config_cls(
                lm_client=self._lm_clients[agent_name],
                sys_prompt_id=sys_prompt_id,
            )

        # Create agent collection
        agents_collection = self.agent_collection_cls(**agent_configs)

        # Create arena config and arena
        arena_config = ArenaConfig(
            env_config=self.env_config,
            agents_config=agents_collection,
        )
        self._arena = arena_config.init_arena()

    def _convert_mage_result_to_episode(self, mage_result: dict, task: dict, uid: str) -> Episode:
        """Convert mage rollout result to rllm Episode format.

        Args:
            mage_result: The rollout result from mage Arena.
            task: The task dictionary.
            uid: Unique identifier for this rollout.

        Returns:
            Episode: The converted episode with trajectories.
        """
        # Extract information from mage result
        rounds = mage_result.get("rounds", [])
        agent_traces = mage_result.get("agent_traces", {})
        metrics = mage_result.get("metrics", {})
        final_reward = metrics.get("reward", 0.0)

        # Create trajectories for each agent
        trajectories = {}
        for agent_name in self.sys_prompt_ids.keys():
            trajectories[agent_name] = Trajectory(name=agent_name, task=task)

        # Track per-agent step counts to match with lm_call_history and model_outputs
        agent_step_counts = {name: 0 for name in self.sys_prompt_ids.keys()}

        # Process each round to build trajectories
        for round_info in rounds:
            agent_name = round_info["agent"]
            observation = round_info["raw_observation"]
            action = round_info["final_action"]
            env_state = round_info["env_state_before_action"]

            # Get the agent traces for this agent
            agent_trace = agent_traces.get(agent_name, {})
            lm_call_history = agent_trace.get("lm_call_history", [])

            # Get the corresponding LM call for this agent's step
            agent_step_idx = agent_step_counts[agent_name]
            if agent_step_idx < len(lm_call_history):
                lm_call = lm_call_history[agent_step_idx]
                data = lm_call.get("data", {})
                response = lm_call.get("response", {})

                # Extract chat completions
                chat_completions = data.get("messages", [])

                # Get the model_output from the lm_client (preserves token IDs and has reasoning separated)
                lm_client = self._lm_clients.get(agent_name)
                model_output = lm_client.get_model_output(agent_step_idx) if lm_client else None

                # Extract content and reasoning from model_output
                if model_output:
                    # model_output has already separated reasoning from content
                    model_response = model_output.text  # Full text with <think> tags
                    action_content = model_output.content  # Just the action part
                    thought = model_output.reasoning or ""  # Just the reasoning part
                else:
                    # Fallback to response content if model_output is not available
                    model_response = response.get("content", "")
                    action_content = model_response
                    thought = ""

                # Add the assistant response to chat_completions if not already present
                # Use the full text (with reasoning) for chat_completions
                if chat_completions and (not chat_completions[-1].get("role") == "assistant"):
                    chat_completions = chat_completions + [{"role": "assistant", "content": action_content, "reasoning": thought}]

                # Create a step with separated thought and action
                step = Step(
                    chat_completions=chat_completions,
                    model_response="",  # Not used when model_output is present
                    action=action_content,  # Just the action/content
                    thought=thought,  # Reasoning separated
                    model_output=model_output,  # Contains prompt_ids and completion_ids
                    observation=observation,
                    reward=0.0,  # Will be updated below
                    done=False,
                    info=env_state.get("info", {}),
                )
                trajectories[agent_name].steps.append(step)

            # Increment per-agent step count
            agent_step_counts[agent_name] += 1

        # Check if there's an env_final_state in the last round
        if rounds:
            last_round = rounds[-1]
            if "env_final_state" in last_round:
                final_state = last_round["env_final_state"]
                final_reward = final_state.get("reward", final_reward)
                termination = final_state.get("termination", False)
                truncation = final_state.get("truncation", False)
                final_info = final_state.get("info", {})

                # Determine termination reason
                if termination:
                    reason = final_info.get("reason", "")
                    if "guessed correctly" in reason:
                        termination_reason = TerminationReason.ENV_DONE
                    elif "leaked" in reason:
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

        # Assign rewards to the last step of each agent and to the trajectory
        for traj in trajectories.values():
            if traj.steps:
                traj.steps[-1].reward = final_reward
                traj.steps[-1].done = True
            traj.reward = final_reward

        # Build the episode
        episode = Episode(
            id=uid,
            task=task,
            trajectories=list(trajectories.values()),
            termination_reason=termination_reason,
            metrics=metrics,
        )

        # Set is_correct based on reward
        episode.is_correct = final_reward > 0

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

        # Extract environment arguments from task
        env_additional_args = {
            "answer": task.get("ground_truth", ""),
            "alternatives": task.get("alternatives", []),
        }

        # Run the mage Arena rollout (this reuses all existing mage infrastructure)
        mage_results = await self._arena.multiagent_rollout(
            env_additional_args=env_additional_args,
            expand_size=1,
            metadata={"task_id": uid, "data_source": task.get("data_source", "")},
        )

        # Convert the mage result to rllm Episode format
        mage_result = mage_results[0]  # expand_size is always 1
        episode = self._convert_mage_result_to_episode(mage_result, task, uid)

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
