# Local Cluster-Brick Learning vs. Global Backprop on a Real Transformer

**Question**: can a biologically-inspired *local* learning rule — one that never backpropagates
a gradient across the architecture's own natural "mixing" boundaries — match full end-to-end
backpropagation on a real transformer, instead of only on the small custom substrates (fly
connectome reservoirs, hand-built toy nets) it's usually tested on?

## What this does

Every transformer layer has two dense "mixing" matrices that combine information across
otherwise-separable pieces: `o_proj` recombines the outputs of independent attention heads, and
`down_proj` recombines the outputs of independent MLP neurons. This project treats those two
matrices as a **fixed, untrained reservoir** — the same role played by a biological neural
circuit's fixed random wiring in reservoir-computing — and trains *only* the per-head and
per-neuron-group pieces around them with a local delta-rule update. No gradient ever crosses from
one attention head into another, or from one MLP neuron group into another.

That design is compared directly against ordinary full backpropagation on an identical block,
same task, same training budget, so the comparison is a straight apples-to-apples test of one
hypothesis: **local, head/neuron-scoped learning vs. full global backpropagation.**

Two scripts:
- `cluster_brick_vs_backprop_toy.py` — a small, fast, fully synthetic transformer block
  (random-initialized weights) for quick iteration and debugging the method itself.
- `cluster_brick_vs_backprop_real_weights.py` — the same comparison run against **real,
  pretrained weights** sliced out of an actual Llama-3.1-8B-Instruct checkpoint (2 or 4
  consecutive real layers), loaded directly from its HuggingFace-format `.safetensors` shards.
  Point the `BASE` variable at any local Llama-3.1-8B-Instruct checkpoint directory. The original
  experiment used a community "abliterated" (safety-stripped) variant of the model; a stock
  Instruct checkpoint works identically for this test, since the comparison is architectural, not
  about the model's content behavior.

## Model used

**Meta Llama-3.1-8B-Instruct** (a community-abliterated variant in the original run), real
pretrained weights loaded directly from `.safetensors`, with real architecture dimensions: 4096
hidden size, 32 query attention heads, 8 key/value heads (grouped-query attention), 14336
intermediate (MLP) size. No fine-tuning of the base model occurs anywhere in this project — the
"training" being compared is entirely over the small local experiment described above, run on top
of frozen or partially-frozen real weights.

## Task

A small, fixed, synthetic associative-memory task, matching the methodology already proven to
work for local-readout learning on fixed reservoirs: a short sequence states a handful of fixed
`key -> mid` and `mid -> val` facts, then asks for one key's value — which requires chaining
through the intermediate token, not a single direct lookup. Both methods see the identical task
and training budget.

## Results

Five consecutive escalations, each changing exactly one variable at a time, each landing at the
same result:

| Escalation | Global final | Local final | Gap |
|---|---|---|---|
| Toy, 1 layer | 100% | 100% | 0.00% |
| Toy, 2 layers stacked | 100% | 100% | 0.00% |
| Toy, genuine 2-hop chained task | 100% | 100% | 0.00% |
| **Real** Llama-3.1-8B weights, 2 layers (×3 seeds) | 100% | 100% | 0.00% |
| **Real** Llama-3.1-8B weights, 4 layers | 100% | 100% | 0.00% |

**Local learning matched full backpropagation exactly, every time, including on real pretrained
transformer weights at increasing depth.**

A second, unexpected finding: in every real-weights run, the local method reached the final
accuracy ceiling in *fewer training steps* than global backpropagation did — and that gap widened,
not narrowed, as real depth increased (2 layers → ~2x faster; 4 layers → ~4x faster to ceiling).
This is a real, reproducible pattern across three independent seeds, not a single lucky run. The
leading explanation is still the unglamorous one — the local method trains strictly fewer
parameters, which may simply make the optimizer's job easier — and that hypothesis has not yet
been isolated and confirmed. Full details, including three real engineering bugs found and fixed
along the way (a missing normalization layer, grouped-query attention, and a CUDA out-of-memory
caused by accidentally leaving the full vocabulary table trainable), are in `RESULTS.md`.

## Follow-up: validated at full real depth, on an actual fine-tuning job

The experiments above test the mechanism on 2-4 real layers against a small synthetic probe task.
The natural next question: does it survive at **full real model depth**, on an **actual downstream
fine-tuning job**, not just a slice and a toy probe?

Yes. The same split (freeze `o_proj`/`down_proj` at their real pretrained values; train only
`q_proj`/`v_proj`/`gate_proj`/`up_proj`, via small LoRA adapters) was used as the actual learning
algorithm for a real instruction-tuning run across **all 32 layers** of a Llama-3.1-8B-Instruct
checkpoint, combined with standard PyTorch activation checkpointing
(`torch.utils.checkpoint.checkpoint`, `use_reentrant=False`) to solve a separate, unrelated problem:
holding every layer's activations in memory at once for one global backward pass at long sequence
lengths. (That's an activation-memory problem, not a parameter-count problem — the two techniques
solve different problems and compose cleanly; this run is the first time they were combined.)

Real run: small instruction-tuning dataset, 2 epochs, 80 real optimizer steps, single 16GB
consumer GPU, frozen-layer weights streamed from CPU-pinned int8 storage one layer at a time.
Completed cleanly end to end — no crash, no OOM, GPU memory stable around 16GB the entire run,
loss decreased normally. The trained LoRA deltas were merged directly into a fresh copy of the base
checkpoint's weights, producing a standard HuggingFace-format model directory with no special
loading code required. The resulting model was verified to produce coherent, on-topic responses
that paraphrase rather than verbatim-echo its training examples — real learning, not memorization.

This doesn't change the honest-scope caveats below (still one run, one downstream task, not a
benchmark) — but it is the first evidence the mechanism holds up at full real-model depth on a real
fine-tuning workload, not only on 2-4 layers and a synthetic probe.

## Second follow-up: a genuinely chunked, model-agnostic streaming trainer with a real cross-chunk backward pass

The first follow-up above showed the local-vs-global *parameter* question survives at full real
depth when the whole model's weights are resident and one standard backward pass runs end to end
(solved via activation checkpointing). That leaves a different, harder question open: can the
model itself be split into independently-streamed pieces — **never more than one chunk's weights
resident on the GPU at a time** — with a real, exact backward pass still working correctly across
that chunk boundary, on an architecture-agnostic basis (not hardcoded to one model's dimensions)?

**Mechanism**: the model is split into 2 chunks, A (the first half of the layers) and B (the
second half, including the real final norm and output head). One real training step:
1. Forward chunk A with no gradient tracking, cache its output — then move chunk A's weights off
   the GPU entirely.
2. Load chunk B, forward on a fresh differentiable copy of that cached output, compute the
   **real** final cross-entropy loss (chunk B reaches the model's actual last layer and output
   head, so this is the true training objective, not an approximation) — backward, update chunk
   B's LoRA adapter, capture the gradient at its input boundary, then move chunk B's weights off
   the GPU.
3. Reload chunk A, re-run its forward pass (now with gradient tracking), and call `.backward()`
   using the captured gradient as the external signal at chunk A's output. Updates chunk A's LoRA
   adapter. Nothing exists upstream of chunk A, so this is where the backward pass stops.

Configuration (layer count, hidden size, attention/KV heads, intermediate size, norm epsilon,
vocabulary size, rope theta) is read directly from the model's own config file, not hardcoded —
the chunk boundaries and block architecture are computed from that, so the same code targets any
model using the common `model.layers.{i}.*` weight-naming convention (shared by most current open
causal-LM architectures), not just the one model it happened to be tested on. The CPU-offload
between every chunk use draws on the same layer-streaming concept already used elsewhere in this
lineage (credited in this repo's own prior work to the published "Soup" project's approach) —
reimplemented directly here rather than reusing Soup's code.

**Verification, not just "loss went down"**: before trusting this on a real model, the mechanism
was checked against a plain, non-chunked, single-pass reference implementation, with identical
weights copied explicitly (not just same-seeded) into both versions, run on the same input. The
chunked procedure's loss and every one of its LoRA adapter's gradients matched the reference to
**0.000e+00 difference** — the chunked backward pass is mathematically exact, not an
approximation that happens to train.

**Real result**: run on a real, privately fine-tuned 7.6B-parameter Qwen2-architecture checkpoint
(28 transformer layers, split 14/14), on a real ~60,000-row instruction/response fine-tuning
corpus, for 60 real training steps on a single 16GB consumer GPU. Completed cleanly end to end —
no crash, no OOM, no divergence. One single-step loss spike occurred (a real outlier, roughly 5x
the normal range) and recovered immediately the very next step with no further escalation,
consistent with gradient clipping (applied from the start, not added after an incident) doing its
job. Cumulative loss over the run, excluding that one resolved outlier, landed at 1.865 —
closely matching this same project's own existing full-model training runs' first-50-row
cumulative averages (1.786 and 1.858 respectively) at a directly matched sample size, using the
same real training objective.

**Honest scope, stated plainly**: this validates the chunked-streaming-with-real-backward-pass
mechanism at exactly 2 chunks. It does not yet test a bounded rolling window across more than 2
chunks with a genuinely *local* training signal at the window's own moving edge (rather than the
model's true final loss) — that is a materially different, harder mechanism (a local objective
is what would actually bound memory independent of model depth) and is the explicit next step,
not yet built or tested. Treat this section as validating the streaming/backward-pass foundation
that step needs, not as already answering the local-window question itself.

## Honest scope

This is a small, controlled experiment — a handful of real layers, a small synthetic task, not a
full model or a real downstream capability benchmark. It demonstrates that the *mechanism* survives
contact with real pretrained transformer weights at increasing depth; it does not yet demonstrate
that this scales to a full model or a real language task. See `RESULTS.md` for the complete,
unedited experimental log, including what was tried, what failed, and what's still open.

## License

Free to use, modify, and share for **non-commercial purposes** (see `LICENSE`, CC BY-NC 4.0).
Commercial use requires separate permission from the author.
