# Unlearning Depth Probe via Activation Patching

**Theme:** AI Research Innovation
**One-liner:** A diagnostic that uses layer-wise activation patching to measure whether an unlearning algorithm erased a concept from internal representations or just trained the model to suppress its output.

## Problem

Nearly every unlearning evaluation is behavioral: does the model stop producing forbidden content on the forget set? But ROME-style work showed that surface behavior and internal representation can diverge — a model can learn to refuse while still computing the answer internally. For safety-critical unlearning (hazardous knowledge, GDPR erasure), that gap is exactly the failure mode that matters. The field has no standard mechanistic metric that distinguishes deep erasure from shallow suppression, so published "unlearned" models may be far more recoverable than claimed.

## The sketch

Take a pre-unlearning checkpoint and a post-unlearning checkpoint of the same model. For each example in the forget set, run activation patching: substitute the post-unlearning model's residual-stream activations at layer L with those from the pre-unlearning model, then measure whether the "forgotten" behavior (correct answer probability, refusal collapse) is restored. Sweep L from 0 to N and record a per-layer recovery score. Early-layer restoration = shallow unlearning (erasure never reached the embedding; suppression happens only in late-layer routing). Late-layer-only or no restoration = deep unlearning. Run this sweep across four algorithm families — gradient ascent on forget set, RMU, task-vector negation, ROME-forget — to produce comparative depth profiles on the WMDP benchmark forget split. Then test whether depth score predicts jailbreak susceptibility on held-out adversarial prompts.

## Why now

TransformerLens and baukit make residual-stream patching across model versions routine. RMU (2024) and the WMDP benchmark (2024) provide a mature forget set and strong baselines. Patchscopes (2024) established that cross-checkpoint patching is coherent when the base architecture is fixed — which is exactly the pre/post-unlearning setting. The mechanistic interpretability community and the unlearning community have not yet joined hands here.

## Demo surface

A single figure: layer-wise recovery curves for four unlearning algorithms on the same forget examples — one flat near zero (deep), one that jumps early (shallow suppression), one intermediate. A second panel showing Spearman correlation between each algorithm's depth score and its jailbreak recovery rate on adversarial probes.

## Risks / honest take

Activation patching across pre/post checkpoints assumes the residual stream is comparable enough to make layer-L substitutions meaningful; if unlearning shifts representations nonlinearly across all layers simultaneously, the sweep conflates "geometric drift" with "semantic recovery." Also, WMDP forget examples may be too narrow — a depth score calibrated on biosecurity knowledge may not generalize to other forget targets.

## Stack guess

Python, TransformerLens (or baukit for non-GPT architectures), Llama-3-8B or Mistral-7B, WMDP forget split, matplotlib/seaborn for layer-curve plots, optional: simple MLP jailbreak probe trained on pre-unlearning activations as a ground-truth recovery detector.

---

_Spawned from [auto-brainstorm](https://github.com/zizhao-hu/auto-brainstorm) on 2026-04-25. Theme: `ai-research`. This repo is auto-generated — if no one stars, forks, or files an issue within 7 days, it gets garbage-collected._
