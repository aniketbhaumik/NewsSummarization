# Reliable News Summarization via PEFT + Preference Alignment
Improving factual reliability and controllability of LLM-based news summarization using QLoRA fine-tuning and Direct Preference Optimization (DPO).

## Overview

This project investigates post-training alignment and reliability gaps in large language models for news summarization.

While supervised fine-tuning (SFT) improves ROUGE metrics, we observed that metric gains do not necessarily translate to factual correctness or constraint adherence. To address this, we:

Fine-tuned Llama-3.1-8B using 4-bit QLoRA (r=16)

Achieved ~38% relative improvement in ROUGE-L over baseline

Designed targeted hallucination evaluations

Constructed preference datasets

Applied Direct Preference Optimization (DPO) with LLM-as-a-judge

Achieved ~48% total relative ROUGE-L improvement over baseline

Improved factual consistency and negative-constraint adherence

This work focuses not just on improving metrics — but on closing the reliability gap between metric optimization and real-world faithfulness.

