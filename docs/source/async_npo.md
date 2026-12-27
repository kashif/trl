# Async NPO

[Nesterov Policy Optimization](https://huggingface.co/papers/2612.41057) (NPO) is an off-policy method for asynchronous training, where the rollouts come from a stale, possibly quantized, copy of the policy. Instead of correcting them with importance ratios, it regularizes the policy toward a moving anchor: a slow average of the policy's weights, extrapolated toward the current ones.

To use NPO, you can use the [`experimental.async_npo.AsyncNPOTrainer`] class in `trl.experimental.async_npo`. It is an [`AsyncGRPOTrainer`] with another loss, so everything in [its documentation](async_grpo_trainer) about the vLLM server, tools, environments and weight syncing applies.

## Usage

Start the vLLM server as for [`AsyncGRPOTrainer`](async_grpo_trainer), adding `--max-logprobs 128` to use the paper's `num_sampler_logprobs`:

```python
from datasets import load_dataset
from trl.experimental.async_npo import AsyncNPOConfig, AsyncNPOTrainer
from trl.rewards import accuracy_reward

training_args = AsyncNPOConfig(
    anchor_decay=0.99,  # β in the paper
    anchor_lookahead=0.9,  # α in the paper
    num_sampler_logprobs=128,  # needs `vllm serve ... --max-logprobs 128`
)
trainer = AsyncNPOTrainer(
    model="Qwen/Qwen3-4B",
    reward_funcs=accuracy_reward,
    train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"),
    args=training_args,
)
trainer.train()
```

## How it works

After every optimizer step, the slow average  \\( m \\) and the anchor  \\( \phi \\) follow the policy  \\( \theta \\):

$$
m \leftarrow \beta m + (1 - \beta) \theta, \qquad \phi \leftarrow \alpha \theta + (1 - \alpha) m.
$$

With  \\( d(v) = \log \pi_\theta(v) - \log \pi_\phi(v) \\) and  \\( \mu \\) the vLLM sampler, the loss of a sampled token  \\( o_t \\) is

$$
\mathcal{L}_t(\theta) = - \hat{A} \left( d(o_t) - \mathbb{E}_{v \sim \mu} \left[ d(v) \right] \right) + \frac{1}{2} \operatorname{Var}_{v \sim \mu} \left[ d(v) \right],
$$

averaged over the trained tokens of the optimizer step. The mean and variance are taken over the sampler's `num_sampler_logprobs` most likely tokens, plus one bucket for the rest of the vocabulary. The advantage  \\( \hat{A} \\) is the reward minus the mean of its group. It is not divided by the standard deviation, so the scale of the rewards sets the strength of the regularization.

As in [`AsyncGRPOTrainer`], a group whose rewards are all equal is dropped. The paper trains on these groups too: their advantage is zero, but they still pull the policy toward the anchor.

The anchor isn't the one of the [`BEMACallback`]. BEMA adds the displacement from the *initial* weights to a moving average, which removes its lag and can put the result ahead of the policy. NPO needs that lag: its anchor always stays between the slow average and the policy, with  \\( \theta - \phi = (1 - \alpha)(\theta - m) \\), so that the regularization pulls the policy back.

In the paper's ablation,  \\( \beta = 0.999 \\) preserves the model's general capability better than  \\( \beta = 0.99 \\) at a small cost in accuracy, while training collapses with  \\( \alpha = 0.99 \\), whose anchor is too close to the policy to regularize it.

The probability of the bucket that holds the rest of the vocabulary is computed as in [`AsyncGRPOTrainer`]: one minus the probability of the sampler's tokens, in float32. The official implementation sums the remaining tokens in float64, which is more precise when their probability is very small.

## Memory, PEFT and distributed training

- Full fine-tuning keeps a frozen copy of the model for the anchor, plus the slow average in float32. Each training step runs one more forward pass, without gradients.
- With PEFT, the anchor is a second, frozen adapter named `"anchor"` on the same base model, so the extra memory is that of two adapters. The averages are those of the adapter's weights, e.g. LoRA's A and B, not of their product. The paper only covers full fine-tuning.
- FSDP2 is supported: the anchor and the slow average are sharded like the policy. As for [`AsyncGRPOTrainer`], DeepSpeed is not.
- The vLLM server must serve an unquantized model: as for [`AsyncGRPOTrainer`], the weight sync can't update a quantized engine. The paper simulates FP4 rollouts by rounding the weights it sends to the server, which TRL doesn't implement.
- Checkpoints hold the slow average in `anchor_slow_weights`, and resuming restores the anchor from it.
- Dropout is disabled, in the model and in the adapters.

## Logged metrics

[`experimental.async_npo.AsyncNPOTrainer`] records the metrics of [`AsyncGRPOTrainer`](async_grpo_trainer#logged-metrics), except the ones about importance ratios and clipping, plus:

- `anchor/centered_log_ratio_abs`: The average absolute value of the term the advantage multiplies, the centered log-ratio of the policy to the anchor.
- `anchor/log_ratio_variance`: The average variance of the log-ratio under the sampler. Half of it is the regularization term of the loss.

## AsyncNPOTrainer

[[autodoc]] experimental.async_npo.AsyncNPOTrainer
    - train
    - save_model
    - push_to_hub

## AsyncNPOConfig

[[autodoc]] experimental.async_npo.AsyncNPOConfig

## AsyncNPORolloutLoop

[[autodoc]] experimental.async_npo.AsyncNPORolloutLoop
    - compute_advantages
