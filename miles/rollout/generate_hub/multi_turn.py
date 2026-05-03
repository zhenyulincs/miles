"""
Multi-turn generation with tool calling and RLix turn-level preempt retry (F3).
"""

import argparse
import os
from copy import deepcopy

from miles.rollout.base_types import (
    EnginePreemptedError,
    GenerateFnInput,
    GenerateFnOutput,
    RLixRouterMetadataError,
)
from miles.rollout.generate_utils.generate_endpoint_utils import (
    _restore_turn_state,
    _snapshot_turn_state,
    compute_prompt_ids_from_sample,
    compute_request_payload,
    update_sample_from_response,
)
from miles.rollout.generate_utils.tool_call_utils import (
    create_tool_call_parser,
    execute_tool_calls,
    update_sample_with_tool_responses,
)
from miles.utils.http_utils import post
from miles.utils.misc import load_function


def _is_scheduler_preempt(output: dict, *, rlix_mode: bool) -> bool:
    """Return True iff this abort is from an RLix scheduler preempt.

    In RLix mode, missing metadata is a bug (router upgrade incomplete), not a
    benign fallback — raise RLixRouterMetadataError so the fatal sentinel fires.
    """
    try:
        finish_type = output["meta_info"]["finish_reason"]["type"]
    except (KeyError, TypeError):
        return False
    if finish_type != "abort":
        return False
    admission_disabled = output.get("meta_info", {}).get("miles_admission_disabled")
    if admission_disabled is None:
        if rlix_mode:
            raise RLixRouterMetadataError(
                "RLix mode: router metadata missing miles_admission_disabled. "
                "Router upgrade incomplete or response bypassed router."
            )
        return False
    return bool(admission_disabled)


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    # ----------------------- Setup -------------------------

    args = input.args
    sample = deepcopy(input.sample)
    tokenizer = input.state.tokenizer
    # F3: assert removed — partial_rollout is supported in RLix mode.

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    execute_tool_function = load_function(args.generate_execute_tool_function_path)

    tool_specs = load_function(args.generate_tool_specs_path)
    tool_call_parser = create_tool_call_parser(tool_specs, args.generate_tool_call_parser)

    multi_samples = []

    # F3: max redispatch attempts = total engine count (not active-only).
    # Using total ensures retry budget covers cases where engines cycle through
    # sleep/wake. Active-only would give retry=1 when only 1 engine is active.
    rollout_num_gpus = int(getattr(args, "rollout_num_gpus", 1))
    rollout_num_gpus_per_engine = int(getattr(args, "rollout_num_gpus_per_engine", 1))
    MAX_TURN_REDISPATCH = max(1, rollout_num_gpus // rollout_num_gpus_per_engine)
    # F3: read per-call so env var changes after module import are reflected (test injection).
    rlix_mode: bool = os.environ.get("RLIX_CONTROL_PLANE") == "rlix"

    # ----------------------- Initial prompts -------------------------

    prompt_tokens_ids = compute_prompt_ids_from_sample(input.state, sample, tools=tool_specs)

    sample.tokens = prompt_tokens_ids.copy()

    for _turn in range(args.generate_max_turns):
        # ----------------------- Call inference endpoint -------------------------

        payload, halt_status = compute_request_payload(args, sample.tokens, input.sampling_params)
        if payload is None:
            sample.status = halt_status
            if args.generate_multi_samples and multi_samples:
                multi_samples[-1].status = halt_status
            break

        # F3: force non-streaming — SSE has no meta_info field so router metadata injection
        # would be missing, breaking the preempt classification loop.
        payload["stream"] = False

        if args.generate_multi_samples:
            sample = deepcopy(input.sample)

        # F3: turn-level redispatch loop (main path for partial_rollout preempt handling).
        snapshot = _snapshot_turn_state(sample)
        output = None
        for attempt in range(MAX_TURN_REDISPATCH):
            output = await post(url, payload)
            # _is_scheduler_preempt raises RLixRouterMetadataError if RLix mode lacks metadata.
            # Do NOT catch it here — let it propagate to fully_async fatal sentinel.
            if _is_scheduler_preempt(output, rlix_mode=rlix_mode):
                _restore_turn_state(sample, snapshot)
                if attempt == MAX_TURN_REDISPATCH - 1:
                    # Exhausted all engines — topology/admission/scheduler bug, fail fast.
                    raise EnginePreemptedError(
                        f"Turn redispatch exhausted after {MAX_TURN_REDISPATCH} attempts. "
                        f"Likely topology/admission/scheduler bug — fail fast."
                    )
                continue  # Router admission already excludes sleeping engines; re-dispatch auto-selects.
            break  # Success / length / non-preempt abort.

        await update_sample_from_response(args, sample, payload=payload, output=output, update_loss_mask=True)

        if args.generate_multi_samples:
            multi_samples.append(deepcopy(sample))

        if output["meta_info"]["finish_reason"]["type"] in ("abort", "length"):
            break

        # ----------------------- Execute tools (commit point — only after successful generation) -------------------------

        _, tool_calls = tool_call_parser.parse_non_stream(output["text"])
        if len(tool_calls) == 0:
            break

        tool_messages = await execute_tool_calls(tool_calls, execute_tool_function)
        update_sample_with_tool_responses(sample, tool_messages, tokenizer=tokenizer)

    return GenerateFnOutput(samples=multi_samples if args.generate_multi_samples else sample)


def _add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--generate-max-turns", type=int, default=16)
    parser.add_argument("--generate-tool-specs-path", type=str)
    parser.add_argument("--generate-tool-call-parser", type=str)
    parser.add_argument("--generate-execute-tool-function-path", type=str)
    parser.add_argument("--generate-multi-samples", action="store_true")


generate.add_arguments = _add_arguments
