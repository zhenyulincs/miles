"""
Utils to integrate SGLang's `/generate` endpoint with RL things like Sample.
"""

from copy import deepcopy
from typing import Any

import numpy as np
import pybase64

from miles.utils.processing_utils import encode_image_for_rollout_engine
from miles.utils.types import Sample


# Make this an isolated function because users may want to compute their own
def compute_prompt_ids_from_sample(state, sample, tools=None):
    prompt = sample.prompt

    if state.processor and sample.multimodal_inputs and any(v is not None for v in sample.multimodal_inputs.values()):
        processor_output = state.processor(text=prompt, **sample.multimodal_inputs)
        prompt_ids = processor_output["input_ids"][0]

        # TODO shall we move it to other places? then can make this function immutable
        sample.multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None

        return prompt_ids
    else:
        if not isinstance(prompt, str):
            prompt = state.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, tools=tools
            )

        return state.tokenizer.encode(prompt, add_special_tokens=False)


def compute_request_payload(
    args,
    input_ids: list[int],
    sampling_params: dict,
    multimodal_inputs: dict | None = None,
) -> tuple[dict[str, Any] | None, Sample.Status | None]:
    sampling_params = deepcopy(sampling_params)
    max_new_tokens = sampling_params.pop("max_new_tokens", args.rollout_max_response_len)
    if x := args.rollout_max_context_len:
        max_new_tokens = min(max_new_tokens, x - len(input_ids))
    if max_new_tokens <= 0:
        return None, Sample.Status.TRUNCATED

    payload = {
        "input_ids": input_ids,
        "sampling_params": {**sampling_params, "max_new_tokens": max_new_tokens},
        "return_logprob": True,
        "return_routed_experts": args.use_rollout_routing_replay,
    }
    if image_data := (multimodal_inputs or {}).get("images"):
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

    return payload, None


# ---------------------------------------------------------------------------
# F3: Turn-level snapshot/restore for preempt redispatch
# ---------------------------------------------------------------------------

def _snapshot_turn_state(sample: Sample) -> dict:
    """Snapshot the trailing-edge lengths of mutable sample fields.

    Records lengths (not deep copies) so restore is O(increment length),
    not O(full sample size). Only fields that update_sample_from_response
    appends to are tracked.
    """
    return {
        "tokens_len": len(sample.tokens) if sample.tokens is not None else 0,
        "response_len": len(sample.response) if sample.response is not None else 0,
        "weight_versions_len": len(sample.weight_versions) if hasattr(sample, "weight_versions") and sample.weight_versions is not None else 0,
        "loss_mask_len": len(sample.loss_mask) if hasattr(sample, "loss_mask") and sample.loss_mask is not None else 0,
    }


def _restore_turn_state(sample: Sample, snapshot: dict) -> None:
    """Truncate mutable sample fields back to snapshot lengths.

    Only discards the increment added by the preempted turn; turns N-1 and
    earlier are preserved (commit-point safety invariant: tool_calls/env_step
    only execute after successful generation, so earlier turns are clean).
    """
    tokens_len = snapshot["tokens_len"]
    if sample.tokens is not None and len(sample.tokens) > tokens_len:
        sample.tokens = sample.tokens[:tokens_len]

    response_len = snapshot["response_len"]
    if sample.response is not None and len(sample.response) > response_len:
        sample.response = sample.response[:response_len]

    wv_len = snapshot["weight_versions_len"]
    if hasattr(sample, "weight_versions") and sample.weight_versions is not None and len(sample.weight_versions) > wv_len:
        sample.weight_versions = sample.weight_versions[:wv_len]

    lm_len = snapshot["loss_mask_len"]
    if hasattr(sample, "loss_mask") and sample.loss_mask is not None and len(sample.loss_mask) > lm_len:
        sample.loss_mask = sample.loss_mask[:lm_len]


async def update_sample_from_response(
    args, sample: Sample, payload: dict, output: dict, update_loss_mask: bool = False
):
    # Initialize sample.tokens for the first turn
    if (len(sample.response) == 0) and not sample.tokens:
        sample.tokens = payload["input_ids"]

    if args.use_miles_router and "RadixTreeMiddleware" in args.miles_router_middleware_paths:
        from miles.router.middleware_hub.radix_tree_middleware import postprocess_sample_with_radix_tree

        # TODO may rename to match
        await postprocess_sample_with_radix_tree(args, sample, output)

        assert not update_loss_mask, "This code branch has not implemented update_loss_mask"
    else:
        if x := output["meta_info"].get("output_token_logprobs"):
            new_response_tokens = [item[1] for item in x]
            new_response_log_probs = [item[0] for item in x]
        else:
            new_response_tokens, new_response_log_probs = [], []

        # Update sample with tokens directly - avoiding re-tokenization
        sample.tokens = sample.tokens + new_response_tokens
        sample.response_length += len(new_response_tokens)
        sample.response += output["text"]

        if sample.rollout_log_probs is None:
            sample.rollout_log_probs = []
        sample.rollout_log_probs += new_response_log_probs

        if update_loss_mask:
            if sample.loss_mask is None:
                sample.loss_mask = []
            sample.loss_mask += [1] * len(new_response_tokens)

    # TODO handle multi-turn cases (may need concat instead of assignment)
    sample.rollout_routed_experts = get_rollout_topk_from_response(args, output, sample, "routed_experts")

    # TODO may unify (currently there are both methods inside Sample and separate functions)
    sample.update_from_meta_info(args, output["meta_info"])


def get_rollout_topk_from_response(args, output, sample, key):
    info = output["meta_info"].get(key)
    if info is None:
        return None
    x = np.frombuffer(pybase64.b64decode(info.encode("ascii")), dtype=np.int32)
    return x.reshape(len(sample.tokens) - 1, args.num_layers, args.moe_router_topk)
