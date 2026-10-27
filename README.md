# Llama LoRA Fine-Tuning

A beginner-friendly project demonstrating local fine-tuning of Llama 3.2 1B Instruct using MLX-LM and LoRA on Apple Silicon.

## Overview

- Run a pretrained language model locally.
- Prepare a conversational JSONL dataset.
- Fine-tune using LoRA.
- Save and load the fine-tuned adapter.
- Generate responses using the adapter.

## Tech Stack

- Python
- MLX-LM
- Llama 3.2 1B Instruct (4-bit)
- LoRA
- JSONL

## Dataset

The fictional ShopEase dataset contains 8 examples: 7 for training and 1 for validation.

This is an educational experiment, not a production-ready model.

## Setup

Create a virtual environment, activate it, and install MLX-LM:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install mlx-lm

## Fine-Tuning

    mlx_lm.lora --model mlx-community/Llama-3.2-1B-Instruct-4bit --train --data ./data --iters 30 --batch-size 1 --num-layers 4 --mask-prompt --adapter-path adapters/shopease

## Generate a Response

    mlx_lm.generate --model mlx-community/Llama-3.2-1B-Instruct-4bit --adapter-path adapters/shopease --prompt "How do I add a product to my ShopEase cart?" --max-tokens 100

## Notes

This is a small educational experiment. The pretrained model is downloaded separately. Check the model license before redistributing model weights or adapters.
