# Llama LoRA Fine-Tuning

A hands-on machine learning project exploring local fine-tuning of **Llama 3.2 1B Instruct** using MLX-LM and LoRA on Apple Silicon. This project includes two experiments: a small, custom shopping assistant dataset and a real-world-style customer IT support dataset from Kaggle.

> **New here?** Follow the full step-by-step [Setup Guide](docs/SETUP-GUIDE.md).

## Overview

This project demonstrates how to fine-tune a pretrained language model locally using parameter-efficient fine-tuning (LoRA).

The repository contains two experiments:

- **Experiment 1 — ShopEase:** Fine-tuning with a small, custom conversational dataset for a fictional shopping application.
- **Experiment 2 — Customer IT Support:** Fine-tuning with English-language customer support tickets derived from a Kaggle dataset.
- **Warm-up — DistilBERT sentiment:** My first fine-tuning practice in Colab ([experiments/00-distilbert-sentiment](experiments/00-distilbert-sentiment/)).

Both Llama experiments use the same pretrained base model, allowing the workflows and generated responses to be explored separately.

## Features

- Run a pretrained LLM locally on Apple Silicon.
- Prepare conversational datasets in JSONL format.
- Fine-tune Llama using LoRA with MLX-LM.
- Save and load separate adapters for different tasks.
- Generate responses with the base model and fine-tuned adapters.
- Compare base-model and fine-tuned outputs.
- Organize training, validation, and test data for experimentation.

## Tech Stack

- **Language:** Python
- **ML framework:** MLX-LM
- **Base model:** `mlx-community/Llama-3.2-1B-Instruct-4bit`
- **Fine-tuning technique:** LoRA
- **Data formats:** CSV and JSONL
- **Platform:** Apple Silicon (macOS)

## Experiment 1: ShopEase Shopping Assistant

### Dataset

The ShopEase experiment uses a custom dataset containing **8 question-and-answer examples**:

- 7 training examples
- 1 validation example

The examples cover product searches, shopping cart operations, order history, profile updates, and customer support.

This experiment demonstrates the basic end-to-end LoRA fine-tuning workflow with a small dataset.

### Fine-Tuning

Run the following command from the project directory:

```bash
mlx_lm.lora \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --train \
  --data ./data \
  --iters 30 \
  --batch-size 1 \
  --num-layers 4 \
  --mask-prompt \
  --adapter-path adapters/shopease
```

### Example Generation

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters/shopease \
  --prompt "How do I add a product to my ShopEase cart?" \
  --max-tokens 100
```

### Results

Example prompt:

> How do I add a product to my ShopEase cart?

The original experiment generated a short response explaining how to add a product to the cart.

![ShopEase fine-tuning terminal output](results/shopease/llama-lora-op.jpeg)

The test run reported approximately **0.83 GB peak memory usage during generation**. This is an example run, not a comprehensive evaluation of model quality.

## Experiment 2: Customer IT Support — Kaggle Dataset

### Dataset

The second experiment uses the **Customer IT Support – Ticket Dataset** obtained from Kaggle.

**Dataset source:** [Customer IT Support – Ticket Dataset on Kaggle](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets)

The selected CSV contains approximately 4,000 customer support records, including fields such as:

- `subject` — Ticket subject
- `body` — Customer's issue or question
- `answer` — Support response
- `type` — Ticket category
- `queue` — Support queue
- `priority` — Ticket priority
- `language` — Ticket language

The preparation script filters for English-language records, handles missing text, removes duplicate records, and converts the selected questions and answers into conversational JSONL format.

The resulting dataset is divided into training, validation, and test sets. The actual number of examples in each split depends on the filtering and deduplication performed by the script.

### Data Preparation

Run:

```bash
python prepare_support_data.py
```

The prepared files are stored in:

```text
data/
├── raw/
│   └── customer-it-support.csv
└── support/
    ├── train.jsonl
    ├── valid.jsonl
    └── test.jsonl
```

### Fine-Tuning

The support model was fine-tuned using the following configuration:

```bash
mlx_lm.lora \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --train \
  --data ./data/support \
  --iters 100 \
  --batch-size 1 \
  --num-layers 4 \
  --mask-prompt \
  --adapter-path adapters/support
```

The experiment completed **100 training iterations**. The support adapter is saved separately from the pretrained base model.

### Generate a Support Response

Example command:

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters/support \
  --prompt "Subject: MacBook Air screen flickering

Support ticket:
My MacBook Air M1 screen flickers occasionally. I have already updated the operating system. What should I do?" \
  --max-tokens 200
```

### Results and Comparison

The repository includes screenshots of the base model and fine-tuned model responding to the same support question.

**Fine-tuned model**

![Customer support response from the fine-tuned model](results/support/support-finetuned.png)

**Base model**

![Customer support response from the base model](results/support/support-base-model.png)

The training run reported a training loss of approximately **1.447** and a validation loss of approximately **1.443**. These values describe the training run; they do not, by themselves, establish that the fine-tuned model provides better support responses.

A more complete evaluation should compare response correctness, relevance, consistency, and performance on the held-out test set.

## Project Structure

```text
llama-lora-finetuning/
├── adapters/
│   ├── shopease/
│   └── support/
├── data/
│   ├── raw/
│   │   └── customer-it-support.csv
│   ├── support/
│   │   ├── train.jsonl
│   │   ├── valid.jsonl
│   │   └── test.jsonl
│   ├── train.jsonl
│   └── valid.jsonl
├── docs/
│   └── SETUP-GUIDE.md
├── experiments/
│   └── 00-distilbert-sentiment/
│       ├── README.md
│       └── fine_tuning_example.ipynb
├── results/
│   ├── shopease/
│   │   └── llama-lora-op.jpeg
│   └── support/
│       ├── support-base-model.png
│       └── support-finetuned.png
├── prepare_support_data.py
├── .gitignore
└── README.md
```

## Setup

Create a virtual environment and install the required tools:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mlx-lm pandas scikit-learn
```

MLX-LM requires a compatible Apple Silicon environment. The commands above assume macOS with a supported Apple Silicon Mac.

For the full walkthrough, including downloading the Kaggle dataset, see the [Setup Guide](docs/SETUP-GUIDE.md).

## Key Learnings

- Preparing conversational datasets for language-model fine-tuning.
- Fine-tuning a quantized Llama model using LoRA.
- Working with custom and externally sourced datasets.
- Separating model adapters for different tasks.
- Comparing base-model and fine-tuned outputs.
- Tracking training and validation loss while recognizing the limitations of small experiments.

## Limitations

- The ShopEase dataset is very small and intended for learning.
- The customer support dataset contains multilingual records, but this experiment filters for English.
- A small number of training iterations may not be sufficient to produce reliable task-specific improvements.
- Generated responses may be generic or incorrect and should not be treated as verified technical support advice.
- Training and validation loss alone are not sufficient to establish real-world performance.

## Dataset and Model Notes

- The pretrained model is downloaded separately and is not included in this repository.
- LoRA adapters contain learned fine-tuning weights.
- The Kaggle dataset, *Customer IT Support – Ticket Dataset* by Tobias Bueck, is licensed under CC BY 4.0. It may be shared with attribution to the original source above.
- Check the base model's license and applicable terms before redistributing model adapters.

---

This repository is an educational exploration of local LLM fine-tuning, dataset preparation, and model evaluation on Apple Silicon.