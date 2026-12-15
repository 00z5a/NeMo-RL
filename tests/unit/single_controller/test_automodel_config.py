# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Early guards for supported AutoModel single-controller configurations."""

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    _validate_automodel_single_controller_config,
    resolve_grpo_chunk_alignment,
    validate_automodel_grpo_chunk_alignment,
    validate_single_controller_config,
)
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers


@pytest.fixture
def config():
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    raw = load_config(
        str(
            repo_root / "examples/configs/grpo_math_1B_automodel_single_controller.yaml"
        )
    )
    return OmegaConf.to_container(raw, resolve=True)


@pytest.mark.parametrize("lookahead", [0, 1, 2, 4])
@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
def test_lookahead_supported(
    config: dict[str, Any], lookahead: int, streaming: bool
) -> None:
    prompts = config["grpo"]["num_prompts_per_step"]
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["async_rl"]["sampler"]["max_lookahead_versions"] = lookahead
    config["async_rl"]["max_inflight_prompts"] = (lookahead + 1) * prompts
    config["async_rl"]["max_buffered_rollouts"] = (lookahead + 1) * prompts
    config["loss_fn"]["use_importance_sampling_correction"] = True
    config["loss_fn"]["force_on_policy_ratio"] = False
    validate_single_controller_config(MasterConfig(**config))


def test_full_batch_training_time_validation_supported(config: dict[str, Any]) -> None:
    config["grpo"].update(val_at_start=True, val_period=10, val_at_end=True)
    config["checkpointing"].update(enabled=True, metric_name="val:accuracy")
    validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "path,value",
    [
        ("on_policy_distillation.enabled", True),
        ("grpo.use_dynamic_sampling", True),
        ("token_capture.enabled", True),
        ("async_rl.sampler.name", "ready_first"),
        ("async_rl.min_groups_for_streaming_train", 0),
        ("async_rl.rollout_failure.max_skipped_prompts", 1),
        ("async_rl.rollout_failure.max_consecutive_dropped_prompts", 1),
        ("policy.generation.backend", "megatron"),
        ("policy.generation.colocated.enabled", True),
        ("policy.generation.vllm_cfg.async_engine", False),
        ("policy.sequence_packing.enabled", True),
        ("policy.automodel_cfg.tensor_parallel_size", 2),
        ("policy.automodel_cfg.dp_replicate_size", 2),
        ("policy.automodel_cfg.cpu_offload", True),
        ("policy.automodel_cfg.custom_parallel_plan", "my.plan"),
        ("policy.automodel_cfg.sequence_parallel", True),
        ("policy.automodel_cfg.lora_cfg.enabled", True),
        ("policy.is_vlm", True),
        ("policy.tokenizer.use_processor", True),
        ("policy.draft.enabled", True),
        ("policy.quant_cfg", "fp8"),
        ("policy.precision", "float16"),
    ],
)
def test_unsupported(config, path, value):
    raw = OmegaConf.create(config)
    OmegaConf.update(raw, path, value, merge=False)
    with pytest.raises(ValueError, match=f"Unsupported: .*{path}"):
        _validate_automodel_single_controller_config(
            MasterConfig(**OmegaConf.to_container(raw, resolve=True))
        )


def test_ppo_unsupported(config):
    config.pop("grpo")
    config["ppo"] = PPOConfig()
    with pytest.raises(ValueError, match="Unsupported: ppo"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


def test_disabled_opd_block_supported(config):
    config["on_policy_distillation"] = {"enabled": False}
    _validate_automodel_single_controller_config(MasterConfig(**config))


def test_megatron_unchanged(config):
    config["policy"]["automodel_cfg"]["enabled"] = False
    config["policy"]["sequence_packing"]["enabled"] = True
    _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("context_parallel_size", [1, 2], ids=["cp1", "cp2"])
def test_dynamic_batching_supported(config, streaming, context_parallel_size):
    alignment = 64 * context_parallel_size
    config["policy"]["automodel_cfg"]["context_parallel_size"] = context_parallel_size
    config["policy"]["make_sequence_length_divisible_by"] = alignment
    config["policy"]["dynamic_batching"].update(
        enabled=True,
        train_mb_tokens=1024,
        logprob_mb_tokens=2048,
        sequence_length_round=alignment,
    )
    if streaming:
        config["async_rl"].update(
            min_groups_for_streaming_train=1, max_groups_for_streaming_train=1
        )
    validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "path,value,error",
    [
        ("policy.dynamic_batching.sequence_length_round", 0, "sequence_length_round"),
        ("policy.make_sequence_length_divisible_by", 3, "divisible"),
        ("policy.make_sequence_length_divisible_by", 128, "divisible"),
        ("policy.dynamic_batching.train_mb_tokens", 1, "train_mb_tokens"),
        ("policy.dynamic_batching.logprob_mb_tokens", 1, "logprob_mb_tokens"),
        ("policy.max_total_sequence_length", 1025, "padded"),
        ("policy.sequence_packing.enabled", True, "sequence_packing"),
        ("grpo.use_dynamic_sampling", True, "use_dynamic_sampling"),
    ],
)
def test_dynamic_unsupported_combinations(config, path, value, error):
    config["policy"]["dynamic_batching"].update(
        enabled=True,
        train_mb_tokens=1024,
        logprob_mb_tokens=2048,
        sequence_length_round=64,
    )
    raw = OmegaConf.create(config)
    OmegaConf.update(raw, path, value, merge=False)
    with pytest.raises(ValueError, match=error):
        _validate_automodel_single_controller_config(
            MasterConfig(**OmegaConf.to_container(raw, resolve=True))
        )


@pytest.mark.parametrize("logprob_budget", [None, 1])
def test_dynamic_skips_unused_logprob_budget(
    config: dict[str, Any], logprob_budget: int | None
) -> None:
    config["loss_fn"].update(force_on_policy_ratio=True, reference_policy_kl_penalty=0)
    config["grpo"]["seq_logprob_error_threshold"] = None
    dynamic = config["policy"]["dynamic_batching"]
    dynamic.update(enabled=True, train_mb_tokens=1024, sequence_length_round=64)
    if logprob_budget is None:
        dynamic.pop("logprob_mb_tokens", None)
    else:
        dynamic["logprob_mb_tokens"] = logprob_budget
    validate_single_controller_config(MasterConfig(**config))
    dynamic["train_mb_tokens"] = 1
    with pytest.raises(ValueError, match="train_mb_tokens"):
        validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("reference_only", [False, True], ids=["policy", "reference"])
def test_dynamic_requires_logprob_budget_for_either_pass(
    config: dict[str, Any], reference_only: bool
) -> None:
    config["loss_fn"].update(
        force_on_policy_ratio=reference_only,
        reference_policy_kl_penalty=0.01 if reference_only else 0,
    )
    config["grpo"].update(
        seq_logprob_error_threshold=None,
        skip_reference_policy_logprobs_calculation=False,
    )
    dynamic = config["policy"]["dynamic_batching"]
    dynamic.update(enabled=True, train_mb_tokens=1024, sequence_length_round=64)
    dynamic.pop("logprob_mb_tokens", None)
    with pytest.raises(ValueError, match="logprob_mb_tokens"):
        validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "prompts,generations,min_groups,error",
    [
        (8, 4, 1, None),
        (8, 4, 4, None),
        (6, 4, 4, "divisible by 4"),
        (8, 2, 4, "fills the entire step"),
        (8, 4, 6, "fills the entire step"),
    ],
)
def test_streaming_aligns_whole_prompt_groups(
    config: dict[str, Any],
    prompts: int,
    generations: int,
    min_groups: int,
    error: str | None,
) -> None:
    config["grpo"].update(
        num_prompts_per_step=prompts, num_generations_per_prompt=generations
    )
    config["policy"].update(train_micro_batch_size=1, logprob_batch_size=1)
    config["async_rl"]["min_groups_for_streaming_train"] = min_groups
    master = MasterConfig(**config)
    if error:
        with pytest.raises(ValueError, match=error):
            resolve_grpo_chunk_alignment(master, policy_dp=16)
            validate_automodel_grpo_chunk_alignment(master, policy_dp=16)
    else:
        assert resolve_grpo_chunk_alignment(master, policy_dp=16) == 4
        validate_automodel_grpo_chunk_alignment(master, policy_dp=16)


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_automodel_sc_rejects_positive_example_nll(
    config: dict[str, Any], streaming: bool, dynamic: bool
) -> None:
    config["policy"]["dynamic_batching"]["enabled"] = dynamic
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["loss_fn"]["positive_example_nll_weight"] = 0.1
    with pytest.raises(ValueError, match=r"loss_fn\.positive_example_nll_weight"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
def test_context_parallel_supported(config: dict[str, Any], streaming: bool) -> None:
    config["policy"]["automodel_cfg"]["context_parallel_size"] = 2
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    validate_single_controller_config(MasterConfig(**config))
