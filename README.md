# Llama LoRA Fine-Tuning

A hands-on project exploring local fine-tuning of **Llama 3.2 1B Instruct** using MLX-LM and LoRA on Apple Silicon.

## Overview

This project demonstrates how to fine-tune a pretrained large language model locally using a small conversational dataset for a fictional shopping application called ShopEase.

- Run a pretrained LLM locally on Apple Silicon.
- Prepare a conversational dataset in JSONL format.
- Fine-tune the model using LoRA.
- Save and load the trained adapter.
- Generate responses using the fine-tuned model.

## Tech Stack

- **Language:** Python
- **ML framework:** MLX-LM
- **Base model:** Llama 3.2 1B Instruct (4-bit)
- **Fine-tuning technique:** LoRA
- **Dataset format:** JSONL

## Dataset

The ShopEase dataset contains **8 question-and-answer examples**:

- 7 training examples
- 1 validation example

The examples cover product searches, shopping cart operations, order history, profile updates, and customer support.

This small dataset is intended for learning and experimentation, not production use.

## Setup

Create and activate a virtual environment, then install MLX-LM:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install mlx-lm

## Fine-Tuning

Run the following command from the project directory:

    mlx_lm.lora \
      --model mlx-community/Llama-3.2-1B-Instruct-4bit \
      --train \
      --data ./data \
      --iters 30 \
      --batch-size 1 \
      --num-layers 4 \
      --mask-prompt \
      --adapter-path adapters/shopease

The experiment completed 30 training iterations. The adapter was saved separately from the pretrained model.

## Generate a Response

Use the saved adapter to generate a response:

    mlx_lm.generate \
      --model mlx-community/Llama-3.2-1B-Instruct-4bit \
      --adapter-path adapters/shopease \
      --prompt "How do I add a product to my ShopEase cart?" \
      --max-tokens 100

## Results

**Example prompt:**

How do I add a product to my ShopEase cart?

**Generated response:**

> Open ShopEase and select Add to Cart.

![Terminal output showing the fine-tuned Llama model generating a ShopEase response](llama-lora-op.jpeg)

The test run reported approximately **0.83 GB peak memory usage** during generation. This is a single example, not a comprehensive evaluation of model quality.

## Project Structure

    llama-lora-finetuning/
    ├── adapters/
    │   └── shopease/
    ├── data/
    │   ├── train.jsonl
    │   └── valid.jsonl
    ├── llama-lora-op.jpeg
    ├── .gitignore
    └── README.md

## Notes

- The pretrained model is downloaded separately and is not included in this repository.
- The adapter contains learned fine-tuning weights.
- This project is an educational experiment using a very small dataset.
- Check the base model's license and applicable terms before redistributing the adapter.

