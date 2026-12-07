---
title: "GeCO's OOD alarm, step by step"
emoji: 🔔
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Why GeCO's OOD score works, and why it first failed
tags:
  - neurips-2026-repro-hackathon
  - neurips-2026-repro
  - reproducibility
  - arxiv:2603.17834
  - explainer
  - robotics
  - out-of-distribution-detection
models:
  - herooooooooo/smolvla-geco-libero-goal
datasets:
  - herooooooooo/repro-generative-control-as-optimization-trace
---

# GeCO's out-of-distribution alarm, step by step

An interactive one-page explainer for one idea from *Generative Control as Optimization: Time Unconditional Flow
Matching for Adaptive and Robust Robotic Control* ([arXiv 2603.17834](https://arxiv.org/abs/2603.17834)): a robot
policy whose action field is trained without a time input can report when a scene is unfamiliar, from the strength of
the field where its optimisation stops. The page lets you choose the step sizes and the number of steps and watch
familiar (LIBERO-Goal) and unfamiliar (LIBERO-Spatial) scenes separate, or fail to.

**Data.** Real, recorded per planning call: closed-loop LIBERO runs of SmolVLA trained with GeCO (one model, evaluated
with both step-size schedules), 100 episodes per suite, 10 planning calls sampled per episode, the field norm after
every refinement step. It comes from the reproduction of the paper's Table 5:
[reproduction Space](https://huggingface.co/spaces/herooooooooo/repro-generative-control-as-optimization) ·
[trained model](https://huggingface.co/herooooooooo/smolvla-geco-libero-goal) ·
[agent trace](https://huggingface.co/datasets/herooooooooo/repro-generative-control-as-optimization-trace).

## The concept, what was confusing, and how this page explains it

<!-- TO BE WRITTEN BY THE AUTHOR BEFORE SUBMISSION (the hackathon requires this section in your own words):
     what the concept is, what was confusing about it, and how the page explains it. -->
