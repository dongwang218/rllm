"""
RllmLMClient: An adapter that wraps rllm's RolloutEngine to work as a mage LMClient.

This allows mage agents to use rllm's RolloutEngine for LLM calls, enabling
integration with rllm's RL training pipeline while reusing mage's game environments.
"""

from typing import Any

from overrides import override

from mage.agents.lm_clients.lm_client import LMClient
from mage.envs.common.msg_space import Message
from rllm.workflows.workflow import TerminationEvent, TerminationReason


class RllmLMClient(LMClient):
    """LMClient adapter that uses rllm's RolloutEngine for inference.

    This client bridges mage's agent system with rllm's rollout engine,
    allowing mage games to be trained using rllm's RL infrastructure.

    The client stores model outputs for later trajectory construction,
    preserving token IDs to avoid retokenization.
    """

    def __init__(
        self,
        rollout_engine,
        role_name: str = "assistant",
        application_id: str = "",
        **kwargs,
    ):
        """Initialize the RllmLMClient.

        Args:
            rollout_engine: The rllm RolloutEngine to use for inference.
            role_name: The role name for the assistant in chat format.
            application_id: Unique identifier for this rollout session.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(role_name=role_name)
        self.rollout_engine = rollout_engine
        self.application_id = application_id
        self.model_name = getattr(rollout_engine, "model", "rllm_model")

        # Store ALL model outputs for trajectory construction (to avoid retokenization)
        # This is a list because an agent may make multiple LLM calls
        self.model_outputs = []

    def set_application_id(self, application_id: str):
        """Set the application ID for this session."""
        self.application_id = application_id

    def reset(self):
        """Reset the stored model outputs for a new episode."""
        self.model_outputs = []

    @override
    async def get_response(
        self, data: dict[str, Any], params: dict[str, Any] | None = None
    ) -> Message:
        """Get a response from the rllm RolloutEngine.

        Args:
            data: Dictionary containing either "messages" (chat format) or "prompt" (text format).
            params: Optional parameters for the generation (currently unused).

        Returns:
            Message: The response message from the model.
        """
        if params is None:
            params = {}

        try:
            if "messages" in data:
                messages = data["messages"]
                # Use the rollout engine's get_model_response method (works with chat messages)
                model_output = await self.rollout_engine.get_model_response(
                    messages=messages,
                    application_id=self.application_id,
                    **params,
                )
            elif "prompt" in data:
                prompt = data["prompt"]
                # Use the rollout engine's completion method
                model_output = await self.rollout_engine.completion(
                    prompt=prompt,
                    application_id=self.application_id,
                    **params,
                )
            else:
                raise ValueError("data must contain either 'messages' or 'prompt'")

            # Store the model output for trajectory construction (preserves token IDs)
            self.model_outputs.append(model_output)

            # Check if response was truncated due to max length
            if getattr(model_output, "finish_reason", None) == "length":
                raise TerminationEvent(TerminationReason.MAX_RESPONSE_LENGTH_EXCEEDED)

            # Extract the response text
            response_text = model_output.text if hasattr(model_output, "text") else str(model_output)

            # Don't store model_output in info dict - it's not JSON serializable
            # We store it in self.model_outputs instead for trajectory construction
            return Message(
                role=self.role_name,
                content=response_text,
                info={
                    "status_ok": True,
                    "finish_reason": getattr(model_output, "finish_reason", None),
                },
            )

        except TerminationEvent:
            # Re-raise TerminationEvent so the workflow can capture the termination reason
            raise
        except Exception as e:
            # Store None for failed calls to keep indexing aligned
            self.model_outputs.append(None)
            # Log the error for debugging
            print(f"[RllmLMClient] {self.role_name} error: {type(e).__name__}: {e}")
            # Return an error message
            return Message(
                role=self.role_name,
                content=f"Error: {str(e)}",
                info={"status_ok": False, "error": str(e)},
            )

    def get_model_output(self, index: int):
        """Get a specific model output by index for trajectory construction.

        Args:
            index: The index of the model output to retrieve.

        Returns:
            ModelOutput or None if index is out of bounds.
        """
        if 0 <= index < len(self.model_outputs):
            return self.model_outputs[index]
        return None

    def get_all_model_outputs(self):
        """Get all stored model outputs for trajectory construction."""
        return self.model_outputs
