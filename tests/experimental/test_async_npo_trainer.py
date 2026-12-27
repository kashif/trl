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

import os
from functools import partial

import numpy as np
import pytest
import torch
import transformers
from accelerate.utils import is_peft_model
from datasets import load_dataset
from packaging.version import Version
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback
from transformers.testing_utils import torch_device
from transformers.utils import is_peft_available

from ..testing_utils import TrlTestCase, is_ampere_or_newer, require_peft


if Version(transformers.__version__) < Version("5.2.0"):
    pytest.skip("AsyncNPOTrainer requires transformers>=5.2.0", allow_module_level=True)

import trl.trainer.async_grpo_trainer as async_grpo_trainer_module
from trl.experimental.async_npo import AsyncNPOConfig, AsyncNPORolloutLoop, AsyncNPOTrainer
from trl.trainer.async_grpo_trainer import DataCollatorForRollout

from ..test_async_grpo_trainer import (  # the fixtures are used by name
    _group,
    _rollout_loop,
    _StubRolloutWorker,
    _tree_row,
    _tree_sample,
    make_vllm_server,  # noqa: F401
    str_length_reward,
    stub_rollout_worker,  # noqa: F401
    stub_weight_transfer,  # noqa: F401
)


if is_peft_available():
    from peft import LoraConfig


class _RecordWeights(TrainerCallback):
    """Copies the trained weights before the first step and after every step, and the anchor's at every step begin."""

    def __init__(self):
        self.trainer = None
        self.policy = []
        self.anchor = []

    def _anchor_weights(self):
        trainer = self.trainer
        if trainer.ref_model is None:
            named = {
                name.replace(".anchor.", ".default."): param
                for name, param in trainer.model.named_parameters()
                if ".anchor." in name
            }
        else:
            named = dict(trainer.accelerator.unwrap_model(trainer.ref_model).named_parameters())
        return {name: param.detach().clone() for name, param in named.items()}

    def _policy_weights(self):
        named = self.trainer.model.named_parameters()
        return {name: param.detach().clone() for name, param in named if param.requires_grad}

    def on_step_begin(self, _args, _state, _control, **_kwargs):
        if not self.policy:
            self.policy.append(self._policy_weights())
        self.anchor.append(self._anchor_weights())

    def on_step_end(self, _args, _state, _control, **_kwargs):
        self.policy.append(self._policy_weights())

    def on_train_end(self, _args, _state, _control, **_kwargs):
        self.anchor.append(self._anchor_weights())


class _RecordFullWeights(_RecordWeights):
    """Gathers the sharded weights. Resharding first, as the anchor's last modules can still be gathered."""

    def _full(self, weights):
        return {n: w.full_tensor() if isinstance(w, DTensor) else w for n, w in weights.items()}

    def _anchor_weights(self):
        self.trainer._anchor_params()
        return self._full(super()._anchor_weights())

    def _policy_weights(self):
        return self._full(super()._policy_weights())


def _assert_anchor_follows_policy(record, decay, lookahead):
    """Replays the anchor of the paper from the policies of a run, unrolling the slow average in fp64."""
    for step, anchor in enumerate(record.anchor):
        assert anchor.keys() == record.policy[0].keys()
        for name in anchor:
            slow = decay**step * record.policy[0][name].double()
            for k in range(1, step + 1):
                slow += (1 - decay) * decay ** (step - k) * record.policy[k][name].double()
            expected = lookahead * record.policy[step][name].double() + (1 - lookahead) * slow
            # The anchor is stored in the dtype the model is loaded in
            rtol = max(1e-5, torch.finfo(anchor[name].dtype).eps)
            torch.testing.assert_close(anchor[name].double(), expected, rtol=rtol, atol=1e-6)


class TestAsyncNPOConfig(TrlTestCase):
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"score_centering": False}, "score_centering", id="score-centering"),
            pytest.param({"anchor_decay": 1.5}, "anchor_decay", id="anchor-decay"),
            pytest.param({"anchor_lookahead": -0.1}, "anchor_lookahead", id="anchor-lookahead"),
        ],
    )
    def test_invalid_values_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            AsyncNPOConfig(output_dir=self.tmp_dir, **kwargs)


class TestAsyncNPORolloutLoop(TrlTestCase):
    def test_advantages_keep_the_scale_of_the_rewards(self):
        loop = _rollout_loop(AsyncNPORolloutLoop)
        rewards = np.array([0.0, 4.0, np.nan, 2.0])
        group = _group([[]] * 4, [[]] * 4)
        group.rewards = rewards

        advantages = loop.compute_advantages(group)
        np.testing.assert_allclose(advantages, [-2.0, 2.0, 0.0, 0.0])

        group.rewards = 10 * rewards + 3
        np.testing.assert_allclose(loop.compute_advantages(group), 10 * advantages)


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
class TestAsyncNPOTrainer(TrlTestCase):
    def _config(self, **kwargs):
        config = {
            "output_dir": self.tmp_dir,
            "learning_rate": 0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            "per_device_train_batch_size": 3,  # reduce the batch size to reduce memory usage
            "num_generations": 3,  # reduce the number of generations to reduce memory usage
            "max_completion_length": 8,  # reduce the completion length to reduce memory usage
            "token_budget": 64,
            # Tiny models are close to uniform over their vocabulary: without top-k, the sampler's top tokens have almost
            # no mass, and the variance of the loss is zero
            "top_k": 5,
            "num_sampler_logprobs": 5,
            "vllm_server_timeout": 5.0,
            "report_to": "none",
        }
        return AsyncNPOConfig(**{**config, **kwargs})

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                id="qwen3-coder-next",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="tree packing of gated DeltaNet layers needs transformers>=5.15.0",
                ),
            ),
        ],
    )
    def test_train(self, model_id, make_vllm_server):  # noqa: F811
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        server = make_vllm_server(model_id)
        record = _RecordWeights()
        # A fast decay, so that the slow average moves away from both the first and the current policy
        training_args = self._config(
            anchor_decay=0.7, anchor_lookahead=0.6, max_steps=4, vllm_server_base_url=server.url
        )
        trainer = AsyncNPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            callbacks=[record],
        )
        record.trainer = trainer

        trainer.train()

        steps = [log for log in trainer.state.log_history if "anchor/log_ratio_variance" in log]
        assert len(steps) == 4
        # The anchor starts as the policy and goes through the same forward, so the first step only sees the rounding of
        # the attention kernel, which is not always deterministic in bf16
        assert steps[0]["anchor/centered_log_ratio_abs"] < 1e-3
        assert steps[0]["anchor/log_ratio_variance"] < 1e-6
        assert all(log["anchor/log_ratio_variance"] > 1e-6 for log in steps[1:])
        assert all(0 < log["sampling/sampler_mass"] <= 1 for log in steps)

        for name, param in record.policy[0].items():
            assert not torch.equal(param, record.policy[-1][name]), f"Parameter {name} has not changed."
        _assert_anchor_follows_policy(record, decay=0.7, lookahead=0.6)
        # vLLM serves the policy, not the anchor
        served = dict(server.model.named_parameters())
        for name, param in record.policy[-1].items():
            torch.testing.assert_close(served[name], param.to(served[name].dtype), rtol=0, atol=0)

    @require_peft
    def test_train_peft_config(self, make_vllm_server):  # noqa: F811
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        record = _RecordWeights()
        trainer = AsyncNPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=self._config(
                anchor_decay=0.7,
                anchor_lookahead=0.6,
                max_steps=4,
                vllm_server_base_url=make_vllm_server(model_id).url,
            ),
            train_dataset=dataset,
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_alpha=64),
            callbacks=[record],
        )
        record.trainer = trainer
        base_params = {n: param.clone() for n, param in trainer.model.named_parameters() if "lora_" not in n}

        trainer.train()

        assert trainer.ref_model is None
        steps = [log for log in trainer.state.log_history if "anchor/log_ratio_variance" in log]
        assert steps[0]["anchor/centered_log_ratio_abs"] < 1e-4
        assert all(log["anchor/log_ratio_variance"] > 1e-7 for log in steps[1:])

        # Only the policy's adapter trains
        assert trainer.model.active_adapters == ["default"]
        trained = [n for n, param in trainer.model.named_parameters() if param.requires_grad]
        assert trained and all(".default." in n for n in trained)
        for name, param in base_params.items():
            assert torch.equal(param, trainer.model.get_parameter(name)), f"Parameter {name} has changed."
        for name, param in record.policy[0].items():
            assert not torch.equal(param, record.policy[-1][name]), f"Parameter {name} has not changed."
        _assert_anchor_follows_policy(record, decay=0.7, lookahead=0.6)

    @require_peft
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_anchor_starts_from_a_trained_adapter(self, make_vllm_server):  # noqa: F811
        from peft import get_peft_model
        from transformers import AutoModelForCausalLM

        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        # Dropout would make the policy differ from an anchor with the same weights
        model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_dropout=0.5))
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_()
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        server = make_vllm_server(model_id)
        trainer = AsyncNPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=self._config(max_steps=1, vllm_server_base_url=server.url),
            train_dataset=dataset,
        )
        trainer.train()

        steps = [log for log in trainer.state.log_history if "anchor/log_ratio_variance" in log]
        assert steps[0]["anchor/centered_log_ratio_abs"] < 1e-3

    @pytest.mark.parametrize("peft", [False, pytest.param(True, marks=require_peft)], ids=["full", "peft"])
    @pytest.mark.usefixtures("stub_rollout_worker")
    def test_resume_from_checkpoint(self, peft, make_vllm_server):  # noqa: F811
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        server = make_vllm_server(model_id)

        def train(max_steps, **train_kwargs):
            record = _RecordWeights()
            trainer = AsyncNPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=self._config(
                    anchor_decay=0.7, max_steps=max_steps, save_steps=2, vllm_server_base_url=server.url
                ),
                train_dataset=dataset,
                peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_alpha=64) if peft else None,
                callbacks=[record],
            )
            record.trainer = trainer
            trainer.train(**train_kwargs)
            return record

        first = train(max_steps=3)
        resumed = train(max_steps=3, resume_from_checkpoint=os.path.join(self.tmp_dir, "checkpoint-2"))

        # `anchor[2]` is the anchor of the third step. Restarting it from the resumed policy would lose its lag
        assert len(resumed.anchor) == 2
        for name, anchor in first.anchor[2].items():
            torch.testing.assert_close(resumed.policy[0][name], first.policy[2][name], rtol=0, atol=0)
            torch.testing.assert_close(resumed.anchor[0][name], anchor, rtol=0, atol=0)
        assert any(not torch.equal(first.anchor[2][name], first.policy[2][name]) for name in first.anchor[2])

    def _toy_trainer(self, vocab_size, **config_kwargs):
        """A trainer whose policy and anchor predict from a small vocabulary, in fp32."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        trainer = AsyncNPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=AsyncNPOConfig(output_dir=self.tmp_dir, bf16=False, max_steps=1, report_to="none", **config_kwargs),
            train_dataset=dataset,
        )
        trainer.current_gradient_accumulation_steps = 1
        for model in (trainer.model, trainer.ref_model):
            # A single unforked sequence has the same attention under SDPA and tree attention
            model.set_attn_implementation("sdpa")
            # Untie the head so setting its logits leaves the hidden states unchanged
            model.config.tie_word_embeddings = False
            model.resize_token_embeddings(vocab_size, mean_resizing=False)
            model.eval()
        return trainer

    @staticmethod
    def _toy_sample(token_ids, sampler, num_sampler_logprobs, support, advantage):
        """The rollout `token_ids`, whose tokens after the first were drawn from the rows of `sampler`."""
        sample = _tree_sample(token_ids, n_prompt=1, advantage=advantage)
        top = sampler.topk(num_sampler_logprobs)
        sample["old_log_probs"][1:] = sampler.log()[range(len(sampler)), token_ids[1:]].cpu().numpy()
        if support is not None:
            sample["sampling_mask"] = np.tile(support, len(sampler))
            sample["sampling_mask_counts"][1:] = len(support)
        padding = np.full((1, num_sampler_logprobs), -1)
        sample["sampler_ids"] = np.concatenate([padding, top.indices.cpu().numpy()])
        sample["sampler_log_probs"] = np.concatenate(
            [np.full((1, num_sampler_logprobs), -np.inf), top.values.log().cpu().numpy()]
        ).astype(np.float32)
        return sample

    @pytest.mark.parametrize("advantage", [-0.7, 0.0, 1.3])
    @pytest.mark.parametrize(
        ("top_k", "num_sampler_logprobs", "temperature"),
        [
            pytest.param(0, 3, 1.0, id="tail"),
            pytest.param(0, 3, 0.7, id="temperature"),
            pytest.param(0, 8, 1.0, id="full-vocabulary"),
            pytest.param(5, 5, 1.0, id="top-k"),
        ],
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_loss_matches_the_objective(self, top_k, num_sampler_logprobs, temperature, advantage):
        # The paper's objective, written on full logits in fp64: with KL taken over the sampler's top tokens plus one
        # bucket for the rest,
        #   h    = log pi(y) - log anchor(y) + KL(sampler || pi) - KL(sampler || anchor)
        #   loss = mean over tokens of -A * h + Var_{v ~ sampler}(log pi(v) - log anchor(v)) / 2
        vocab_size = 8
        trainer = self._toy_trainer(
            vocab_size, top_k=top_k, num_sampler_logprobs=num_sampler_logprobs, temperature=temperature
        )
        model, anchor = trainer.model, trainer.ref_model
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in anchor.parameters():
                param.add_(0.05 * torch.randn(param.shape, generator=generator).to(param))
        support = np.arange(1, 1 + top_k) if top_k else None
        allowed = torch.zeros(vocab_size, dtype=torch.bool, device=torch_device)
        allowed[torch.as_tensor(support) if top_k else slice(None)] = True
        token_ids = [0, 3, 1, 5, 2]
        sampler_logits = torch.randn((len(token_ids) - 1, vocab_size), generator=generator).to(torch_device)
        sampler = sampler_logits.masked_fill(~allowed, -torch.inf).softmax(-1)
        sample = self._toy_sample(token_ids, sampler, num_sampler_logprobs, support, advantage)
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row([sample])]])
        batch = {key: value.to(torch_device) for key, value in batch.items()}

        def log_partition(target):
            # Not `target(...).logits`: the fused head of the anchor, a deep copy, keeps the policy's own forward for it
            hidden = target.base_model(input_ids=torch.tensor([token_ids], device=torch_device)).last_hidden_state
            logits = target.get_output_embeddings()(hidden)[0, :-1].double()
            log_p = (logits / temperature).masked_fill(~allowed, -torch.inf).log_softmax(-1)
            return log_p, partition(log_p.exp()).log()

        def partition(probs):
            head = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, sampler.topk(num_sampler_logprobs).indices, 1)
            buckets = probs[head].view(len(probs), -1)
            if num_sampler_logprobs == allowed.sum():
                return buckets
            return torch.cat([buckets, (probs * ~head).sum(-1, keepdim=True)], dim=-1)

        log_pi, log_pi_buckets = log_partition(model)
        with torch.no_grad():
            log_anchor, log_anchor_buckets = log_partition(anchor)
        q = partition(sampler.double())
        kl_policy = (q * (q.log() - log_pi_buckets)).sum(-1)
        kl_anchor = (q * (q.log() - log_anchor_buckets)).sum(-1)
        sampled = torch.arange(len(sampler)), torch.tensor(token_ids[1:])
        h = log_pi[sampled] - log_anchor[sampled] + kl_policy - kl_anchor
        d = log_pi_buckets - log_anchor_buckets
        variance = (q * d**2).sum(-1) - (q * d).sum(-1) ** 2
        expected_loss = (-advantage * h + variance / 2).mean()
        params = dict(model.named_parameters())
        expected_grads = torch.autograd.grad(expected_loss, list(params.values()), allow_unused=True)

        loss = trainer.compute_loss(model, batch)
        loss.backward()

        assert variance.min() > 1e-6  # the anchor is far enough for the regularizer to count
        torch.testing.assert_close(loss.double(), expected_loss, rtol=1e-4, atol=1e-6)
        scale = max(grad.abs().max() for grad in expected_grads if grad is not None)
        assert scale > 0
        for (name, param), expected in zip(params.items(), expected_grads, strict=True):
            if expected is not None:
                torch.testing.assert_close(
                    param.grad, expected, rtol=1e-3, atol=1e-4 * scale.item(), msg=lambda m, n=name: f"{n}: {m}"
                )
        assert all(param.grad is None for param in anchor.parameters())

    @pytest.mark.parametrize("advantage", [-1.0, 1.0])
    @pytest.mark.parametrize("tail_mass", [2e-2, 2e-6])
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_constant_advantage_has_zero_expected_gradient(self, tail_mass, advantage):
        # At the anchor the regularizer has no gradient, so an advantage that doesn't depend on the sampled token must
        # not move the policy, however far the sampler is from it
        trainer = self._toy_trainer(4, num_sampler_logprobs=2)
        model, anchor = trainer.model, trainer.ref_model
        p = torch.tensor([0.6, 0.4 - tail_mass, tail_mass / 2, tail_mass / 2], device=torch_device)
        # Proportional to p on the tail, which the loss only sees as one bucket
        q = torch.tensor([0.2, 0.8 - tail_mass / 4, tail_mass / 8, tail_mass / 8], device=torch_device)
        with torch.no_grad():
            anchor.load_state_dict(model.state_dict())
            hidden = model.base_model(input_ids=torch.tensor([[1]], device=torch_device)).last_hidden_state[0, 0]
            for target in (model, anchor):
                target.get_output_embeddings().weight.copy_(p.log()[:, None] * hidden / hidden.square().sum())

        collator = DataCollatorForRollout(pad_token_id=0)
        gradients = []
        for token_id, probability in enumerate(q):
            sample = self._toy_sample([1, token_id], q[None], 2, None, advantage)
            batch = {key: value.to(torch_device) for key, value in collator([[_tree_row([sample])]]).items()}
            model.zero_grad()
            trainer.compute_loss(model, batch).backward()
            # Since z_v = w_v @ hidden, grad(w_v) @ hidden / ||hidden||^2 recovers grad(z_v) for this prompt
            grad = model.get_output_embeddings().weight.grad @ hidden / hidden.square().sum()
            gradients.append(probability * grad)
        gradients = torch.stack(gradients)
        assert gradients.abs().max() > 0.05  # each token moves the policy: it is their expectation that vanishes
        torch.testing.assert_close(gradients.sum(0), torch.zeros_like(p), atol=5e-7, rtol=0)

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_loss_is_finite_when_the_policy_drops_the_sampler_tail(self):
        # The policy puts less than fp32 resolution on a tail the sampler still samples from
        trainer = self._toy_trainer(4, num_sampler_logprobs=2)
        model = trainer.model
        p = torch.tensor([0.6, 0.4, 1e-12, 1e-12], device=torch_device)
        q = torch.tensor([0.5, 0.4, 0.05, 0.05], device=torch_device)
        with torch.no_grad():
            hidden = model.base_model(input_ids=torch.tensor([[1]], device=torch_device)).last_hidden_state[0, 0]
            model.get_output_embeddings().weight.copy_(p.log()[:, None] * hidden / hidden.square().sum())
        sample = self._toy_sample([1, 2], q[None], 2, None, advantage=1.0)
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row([sample])]])
        loss = trainer.compute_loss(model, {key: value.to(torch_device) for key, value in batch.items()})
        loss.backward()

        assert torch.isfinite(loss)
        grads = [param.grad for param in model.parameters() if param.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)

    @pytest.mark.parametrize("peft", [False, pytest.param(True, marks=require_peft)], ids=["full", "peft"])
    @pytest.mark.skipif("TRL_TEST_FSDP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    @pytest.mark.usefixtures("stub_rollout_worker")
    def test_fsdp_anchor_body(self, peft, make_vllm_server):  # noqa: F811
        self.tmp_dir = os.path.join(os.environ["TRL_TEST_FSDP_OUTPUT_DIR"], "peft" if peft else "full")
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        def train(**train_kwargs):
            record = _RecordFullWeights()
            trainer = AsyncNPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=self._config(
                    anchor_decay=0.7,
                    anchor_lookahead=0.6,
                    fsdp=True,
                    max_steps=3,
                    save_steps=2,
                    vllm_server_base_url=make_vllm_server(model_id).url,
                ),
                train_dataset=dataset,
                peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=8, lora_alpha=64) if peft else None,
                callbacks=[record],
            )
            record.trainer = trainer
            trainer.train(**train_kwargs)
            assert trainer.is_fsdp_enabled
            assert is_peft_model(trainer.accelerator.unwrap_model(trainer.model)) == peft
            return trainer, record

        trainer, first = train()
        steps = [log for log in trainer.state.log_history if "anchor/log_ratio_variance" in log]
        if trainer.accelerator.is_main_process:
            assert steps[0]["anchor/centered_log_ratio_abs"] < 1e-4
            assert all(log["anchor/centered_log_ratio_abs"] > 1e-4 for log in steps[1:])
        for name, param in first.policy[0].items():
            assert not torch.equal(param, first.policy[-1][name]), f"Parameter {name} has not changed."
        _assert_anchor_follows_policy(first, decay=0.7, lookahead=0.6)

        _, resumed = train(resume_from_checkpoint=os.path.join(self.tmp_dir, "checkpoint-2"))
        for name, anchor in first.anchor[2].items():
            torch.testing.assert_close(resumed.anchor[0][name], anchor, rtol=0, atol=0)

    @pytest.mark.skipif("TRL_TEST_EP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_expert_parallel_anchor_body(self, monkeypatch):
        from transformers.distributed import DistributedConfig

        monkeypatch.setattr(
            async_grpo_trainer_module, "AsyncRolloutWorker", partial(_StubRolloutWorker, samples_per_weight_sync=30)
        )
        world_size = int(os.environ["WORLD_SIZE"])
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        record = _RecordFullWeights()
        trainer = AsyncNPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=self._config(
                output_dir=os.environ["TRL_TEST_EP_OUTPUT_DIR"],
                model_init_kwargs={
                    "dtype": "bfloat16",
                    "distributed_config": DistributedConfig(fsdp_size=world_size, ep_size=world_size),
                },
                anchor_decay=0.7,
                anchor_lookahead=0.6,
                max_steps=3,
                save_only_model=True,
            ),
            train_dataset=dataset,
            callbacks=[record],
        )
        record.trainer = trainer

        trainer.train()

        for name, param in record.policy[0].items():
            assert not torch.equal(param, record.policy[-1][name]), f"Parameter {name} has not changed."
        _assert_anchor_follows_policy(record, decay=0.7, lookahead=0.6)
