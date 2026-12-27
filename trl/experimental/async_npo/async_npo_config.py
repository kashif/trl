# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

from dataclasses import dataclass, field

from ...trainer.async_grpo_config import AsyncGRPOConfig


@dataclass
class AsyncNPOConfig(AsyncGRPOConfig):
    r"""
    Configuration class for the [`experimental.async_npo.AsyncNPOTrainer`].

    [`experimental.async_npo.AsyncNPOConfig`] inherits every parameter from [`AsyncGRPOConfig`] and adds the ones of
    the anchor policy. NPO has no importance ratio, so `epsilon`, `epsilon_high`, `vllm_importance_sampling_clip_min`
    and `vllm_importance_sampling_clip_max` have no effect.

    Parameters:
        anchor_decay (`float`, *optional*, defaults to `0.99`):
            Decay of the slow average of the policy's weights, updated after every optimizer step. Denoted \\( \beta
            \\) in the paper.
        anchor_lookahead (`float`, *optional*, defaults to `0.9`):
            Weight of the current policy in the anchor, the rest being the slow average. The closer to `1.0`, the
            closer the anchor stays to the policy, and the weaker the regularization. Denoted \\( \alpha \\) in the
            paper.
        score_centering (`bool`, *optional*, defaults to `True`):
            Must stay `True`: the NPO loss centers the log-ratio of the policy to the anchor under the vLLM sampler,
            from the same log-probabilities as score centering.
        num_sampler_logprobs (`int`, *optional*, defaults to `20`):
            Number of top log-probabilities requested from the vLLM sampler for every generated token. The rest of the
            vocabulary counts as a single token. The default is the most a vLLM server returns unless it is started
            with a higher `--max-logprobs`; the paper uses `128`.
    """

    anchor_decay: float = field(
        default=0.99,
        metadata={
            "help": "Decay of the slow average of the policy's weights, updated after every optimizer step. Denoted β "
            "in the paper."
        },
    )
    anchor_lookahead: float = field(
        default=0.9,
        metadata={
            "help": "Weight of the current policy in the anchor, the rest being the slow average. The closer to "
            "`1.0`, the closer the anchor stays to the policy, and the weaker the regularization. Denoted α in the "
            "paper."
        },
    )
    score_centering: bool = field(
        default=True,
        metadata={
            "help": "Must stay `True`: the NPO loss centers the log-ratio of the policy to the anchor under the vLLM "
            "sampler, from the same log-probabilities as score centering."
        },
    )
    num_sampler_logprobs: int = field(
        default=20,
        metadata={
            "help": "Number of top log-probabilities requested from the vLLM sampler for every generated token. The "
            "rest of the vocabulary counts as a single token. The default is the most a vLLM server returns unless it "
            "is started with a higher `--max-logprobs`; the paper uses `128`."
        },
    )

    def __post_init__(self):
        super().__post_init__()

        if not self.score_centering:
            raise ValueError(
                "`score_centering=False` is not supported: the NPO loss needs the sampler's top log-probabilities."
            )

        if not 0.0 <= self.anchor_decay <= 1.0:
            raise ValueError(f"`anchor_decay` must be in [0, 1], got {self.anchor_decay}.")

        if not 0.0 <= self.anchor_lookahead <= 1.0:
            raise ValueError(f"`anchor_lookahead` must be in [0, 1], got {self.anchor_lookahead}.")
