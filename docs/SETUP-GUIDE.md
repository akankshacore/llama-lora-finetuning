# Llama LoRA Fine-Tuning — Setup Guide
### *Llama 3.2 1B Instruct + MLX-LM + LoRA on Apple Silicon*

> **What is this?**
> A step-by-step record of fine-tuning a small Llama model **on a Mac, locally**,
> with no cloud GPU and no API key.
>
> Two experiments use the same base model:
> - **ShopEase**: 8 hand-written Q&A pairs for a fictional shopping app. It is small
>   on purpose, to prove the pipeline works end to end.
> - **Customer IT Support**: about 1,400 real-style support tickets from a public
>   Kaggle dataset, turned into training conversations.
>
> Each experiment produces a small **adapter** (about 8 MB), not a new copy of the
> model. You load the base model and add the adapter you want.

<p align="center">
  <img src="../results/support/support-finetuned.png" alt="The fine-tuned support model answering a ticket" width="800">
  <br><i>The support adapter answering a held-out style ticket.</i>
</p>

---

## Table of Contents (Sequence Flow)

1. [Beginner's Glossary](#glossary): *plain-English definitions of key terms*
2. [How the Whole Flow Works](#sequence-flow): *from raw CSV to a fine-tuned answer*
3. [Prerequisites Checklist](#prerequisites): *what you need before starting*
4. [Step 1: Clone & Create the Environment](#step-1): *Python, MLX-LM, pandas*
5. [Step 2: Download the Base Model](#step-2): *happens automatically, about 0.7 GB*
6. [Step 3: Test the Base Model First](#step-3): *before any training*
7. [Step 4: Experiment 1, ShopEase](#step-4): *the 8-example smoke test*
8. [Step 5: Download the Kaggle Dataset](#step-5): *Customer IT Support tickets*
9. [Step 6: Prepare the Support Data](#step-6): *CSV ➔ JSONL, train/valid/test*
10. [Step 7: Fine-Tune the Support Adapter](#step-7): *100 iterations of LoRA*
11. [Step 8: Compare Base vs Fine-Tuned](#step-8): *same question, two models*
12. [Step 9: Evaluate on the Test Set](#step-9): *the number that actually matters*
13. [Command Reference](#commands): *every command in one place*
14. [Troubleshooting](#troubleshooting): *what went wrong, and why*
15. [Best Practices & Licensing](#security): *what you may and may not share*

---

<a id="glossary"></a>
## Beginner's Glossary: What do these terms mean?

If you are new to machine learning or fine-tuning, here is every key term in plain English:

| Term | What it means in plain English |
| :--- | :--- |
| **LLM** | *Large Language Model.* A program trained to predict the next word. Llama is one. |
| **Base model** | The model as published, before we train it further. Here: `mlx-community/Llama-3.2-1B-Instruct-4bit`. |
| **Instruct model** | A base model already tuned to follow instructions and chat. We start from this, not the raw pre-trained one. |
| **Fine-tuning** | Training an existing model a little more on your own examples, so it picks up your tone, format or domain. |
| **LoRA** | *Low-Rank Adaptation.* Instead of changing all of the model's weights, LoRA trains a small set of extra weights alongside them. That is why training fits on a laptop. |
| **Adapter** | The file LoRA produces (`adapters.safetensors`). It holds **only the learned changes**, so it is about 8 MB, not a whole model. |
| **MLX / MLX-LM** | Apple's machine-learning framework for Apple Silicon, plus its toolkit for running and fine-tuning language models. |
| **4-bit quantised** | The model's numbers are stored in 4 bits rather than 16. It is about 4× smaller and faster, with a small loss in quality. |
| **Hugging Face Hub** | The website the base model is downloaded from. MLX-LM fetches it for you on first use. |
| **JSONL** | *JSON Lines.* One JSON object per line. Each line here is one conversation. |
| **`messages` format** | Each example is a list of `{"role": ..., "content": ...}` turns: a `user` question, then the `assistant` answer we want the model to learn. |
| **Train / Valid / Test split** | **Train** is what the model learns from. **Valid** is checked during training to watch for overfitting. **Test** is kept aside and only used at the end. |
| **Iteration** | One training step: the model sees one batch, measures its error and adjusts. |
| **Loss** | A number for "how wrong the model's predictions were". Lower is better, but low loss alone does not prove the answers are good. |
| **Overfitting** | The model memorises training examples instead of learning the pattern. Training loss falls while validation loss rises. |
| **`--mask-prompt`** | Train only on the **assistant's answer**, not on the user's question. We want it to learn how to reply, not how to write tickets. |
| **`--num-layers`** | How many of the model's layers get LoRA weights. Fewer layers means faster training and smaller adapters. |

---

<a id="sequence-flow"></a>
## How the Whole Flow Works

<details>
<summary><b>▶ Click to Expand / Collapse Pipeline Diagram</b> <i>(30 lines)</i></summary>

```text
[Kaggle: Customer IT Support – Ticket Dataset]
          │  download archive.zip (5 CSVs)
          ▼
[dataset-tickets-multi-lang3-4k.csv]   4,000 tickets, 5 languages
          │
          ▼
[prepare_support_data.py]
          ├──► keep language == "en"            → 1,391 rows
          ├──► drop rows with empty body/answer
          ├──► drop duplicate (body, answer)    → 1,390 rows
          ├──► build {"messages": [user, assistant]}
          └──► split 80 / 10 / 10 (seed 42)
          ▼
[data/support/train.jsonl  1,112]  [valid.jsonl  139]  [test.jsonl  139]
          │
          ▼
[mlx_lm.lora --train]  ◄── downloads base model from Hugging Face (first run only)
          │
          ▼
[adapters/support/adapters.safetensors]   ~8 MB of learned weights
          │
          ▼
[mlx_lm.generate  base model + adapter]  ──►  fine-tuned answer
```

</details>

> **100% local.** After the one-time model download, everything runs on your Mac.
> No data is sent anywhere, and no API key or GPU rental is involved.

---

<a id="prerequisites"></a>
## Prerequisites Checklist

Before you begin, make sure you have:

- [x] A **Mac with Apple Silicon** (M1, M2, M3, M4). MLX does **not** run on Intel Macs, Windows or Linux GPUs.
- [x] **macOS 14 (Sonoma) or newer**
- [x] **Python 3.10+**. This project was built on Python 3.14.
- [x] **8 GB RAM minimum.** Training the 1B 4-bit model peaks at a few GB; generation used about **0.83 GB**.
- [x] **About 2 GB free disk** for the model, the dataset and the adapters
- [x] A free **Kaggle account** to download the support dataset ([kaggle.com](https://www.kaggle.com))
- [x] **Git**

> **Check your chip first:** Apple menu ➔ **About This Mac**. If it says
> *Intel*, stop here. MLX will install but will not run.

---

<a id="step-1"></a>
## Step 1: Clone & Create the Environment

```bash
git clone https://github.com/AkankshaDSV/llama-lora-finetuning.git
cd llama-lora-finetuning

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mlx-lm pandas scikit-learn
```

| Package | Why it is needed |
| :--- | :--- |
| `mlx-lm` | Downloads, runs and fine-tunes the model. Pulls in `mlx`, `transformers` and `huggingface_hub`. |
| `pandas` | Reads and filters the Kaggle CSV |
| `scikit-learn` | `train_test_split`, for a reproducible 80/10/10 split |

### Versions this guide was tested with

| Package | Version |
| :--- | :--- |
| `mlx` | 0.32.4 |
| `mlx-lm` | 0.32.2 |
| `pandas` | 3.1.0 |
| `scikit-learn` | 1.9.1 |

> **Activate the environment in every new terminal** (`source .venv/bin/activate`).
> If `mlx_lm.lora` comes back as *"command not found"*, the venv is not active.

Confirm the install:

```bash
mlx_lm.lora --help | head -5
```

---

<a id="step-2"></a>
## Step 2: Download the Base Model

You do **not** need to download anything by hand. The first time any `mlx_lm`
command names the model, it is fetched from Hugging Face and cached:

```text
mlx-community/Llama-3.2-1B-Instruct-4bit
```

The cache lives in:

```text
~/.cache/huggingface/hub/models--mlx-community--Llama-3.2-1B-Instruct-4bit
```

> **Why this model:** it is the `mlx-community` build of Meta's Llama 3.2 1B
> Instruct, already converted to MLX format and quantised to 4 bits. It is small
> enough to fine-tune on a base-model MacBook in minutes.

> The model is **not** stored in this repository, and should not be. It is
> downloaded separately, under Meta's Llama 3.2 licence.

---

<a id="step-3"></a>
## Step 3: Test the Base Model First

Before training anything, confirm the model runs and see what it says **without**
fine-tuning:

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --prompt "How do I add a product to my ShopEase cart?" \
  --max-tokens 100
```

> **Why now:** this proves MLX, the model download and your hardware all work,
> with **no training data involved**. If this fails, nothing later will work, and
> the cause is the environment, not your data.

Keep this output. It is the "before" in every comparison you make later.

---

<a id="step-4"></a>
## Step 4: Experiment 1, ShopEase (smoke test)

### The data

`data/train.jsonl` (7 lines) and `data/valid.jsonl` (1 line) are hand-written.
Every line is one conversation:

```json
{"messages":[{"role":"user","content":"How do I add a product to my cart?"},{"role":"assistant","content":"Open a product and select Add to Cart."}]}
```

> MLX-LM looks for files named exactly **`train.jsonl`** and **`valid.jsonl`**
> (and optionally `test.jsonl`) inside the folder you pass to `--data`. Other
> file names are ignored.

### Train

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

### Generate with the adapter

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters/shopease \
  --prompt "How do I add a product to my ShopEase cart?" \
  --max-tokens 100
```

<img src="../results/shopease/llama-lora-op.jpeg" alt="ShopEase adapter output in the terminal" width="900">

> **What this experiment does and does not show.** Eight examples are far too few
> to teach a model anything reliable. The point is to prove the **pipeline**
> (data format ➔ training ➔ adapter ➔ generation) works on a dataset small enough
> to inspect by eye, before spending time on real data.

---

<a id="step-5"></a>
## Step 5: Download the Kaggle Dataset

**Dataset:** *Customer IT Support – Ticket Dataset* by Tobias Bueck
**Licence:** CC BY 4.0 (attribution required)
**Link used:** [kaggle.com/dsv/10323677](https://www.kaggle.com/dsv/10323677). This DOI link resolves to **version 8** of
[tobiasbueck/multilingual-customer-support-tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets).

### Option A: browser (what we did)

1. Sign in to Kaggle and open the link above
2. Click **Download** ➔ you get **`archive.zip`** (about 60 MB unzipped)
3. Unzip it into `~/Downloads/archive/`:

```bash
unzip ~/Downloads/archive.zip -d ~/Downloads/archive
```

### Option B: Kaggle CLI

```bash
python -m pip install kaggle
# Kaggle ➔ Settings ➔ API ➔ "Create New Token" saves kaggle.json
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

kaggle datasets download -d tobiasbueck/multilingual-customer-support-tickets \
  -p ~/Downloads/archive --unzip
```

### Which file to use

The archive contains five CSVs. We use only one:

| File | Rows | Used? |
| :--- | :--- | :---: |
| **`dataset-tickets-multi-lang3-4k.csv`** | **4,000** | ✅ |
| `dataset-tickets-multi-lang-4-20k.csv` | ~20,000 | ❌ |
| `aa_dataset-tickets-multi-lang-5-2-50-version.csv` | larger | ❌ |
| `dataset-tickets-german_normalized*.csv` | German only | ❌ |

> **Why the 4k file:** it is big enough to be realistic and small enough to train
> on a laptop in minutes. Start here, then move to the 20k file once the pipeline
> is proven.

A copy of this file is kept in the repo as `data/raw/customer-it-support.csv`,
so the experiment can be reproduced even if Kaggle publishes a new version.

### What is inside

| Column | Meaning | Used in training? |
| :--- | :--- | :---: |
| `subject` | Ticket subject line | ✅ (optional) |
| `body` | The customer's issue | ✅ |
| `answer` | The support agent's reply | ✅ (what the model learns) |
| `type`, `queue`, `priority` | Ticket metadata | ❌ |
| `language` | `en`, `de`, `es`, `fr`, `pt` | Filter only |
| `business_type`, `tag_1`…`tag_9` | Extra labels | ❌ |

Language mix in the 4k file:

| `en` | `de` | `es` | `fr` | `pt` |
| :---: | :---: | :---: | :---: | :---: |
| 1,391 | 848 | 812 | 476 | 473 |

---

<a id="step-6"></a>
## Step 6: Prepare the Support Data

### ⚠️ Check the two paths first

`prepare_support_data.py` has two hard-coded paths:

```python
source = Path.home() / "Downloads/archive/dataset-tickets-multi-lang3-4k.csv"
output = Path.home() / "llama-finetune/data/support"
```

> **The output path assumes the project folder is `~/llama-finetune`.** If you
> cloned it as `llama-lora-finetuning` (the default `git clone` name), the script
> **silently writes the files to a different folder** and training then uses the
> old ones. Edit `output` to match where you cloned the repo. You can also point
> `source` at `data/raw/customer-it-support.csv` and skip Step 5 entirely.

### Run it

```bash
python prepare_support_data.py
```

Expected output:

```text
English usable examples: 1390
Train: 1112 | Validation: 139 | Test: 139
Files saved to: .../data/support
First training example:
{ "messages": [ ... ] }
```

### What the script does, and why

| Step | Why |
| :--- | :--- |
| Keep `language == "en"` | Mixing five languages in 1,000 examples teaches none of them well |
| Fill blanks, strip whitespace | Missing values in pandas become the text `"nan"` otherwise |
| Drop rows with empty `body` or `answer` | A question with no answer teaches nothing |
| Drop duplicate `(body, answer)` pairs | Duplicates get memorised, and can leak from train into test |
| Prompt = `Subject: …` + `Support ticket: …` | The same shape you will use when you ask the model later |
| Split 80 / 10 / 10 with `random_state=42` | Reproducible: re-running gives the **same** split |

Each line of `data/support/train.jsonl` looks like:

```json
{"messages": [
  {"role": "user", "content": "Subject: Connectivity issues with Slack affecting team communication today\n\nSupport ticket:\nUnable to access channels or send messages."},
  {"role": "assistant", "content": "We're working on Slack access issues, updates will be shared soon. Apologies for the disruption."}
]}
```

> **Look at a few lines yourself before training.** `head -3 data/support/train.jsonl`.
> Every data problem we have found was visible in the first few lines, and cost
> nothing to catch there.

---

<a id="step-7"></a>
## Step 7: Fine-Tune the Support Adapter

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

### The settings that were used

These come from `adapters/support/adapter_config.json`, which MLX-LM writes on every run:

| Setting | Value | What it means |
| :--- | :--- | :--- |
| `iters` | 100 | Training steps. At batch size 1, that is 100 of the 1,112 examples, **less than one pass** over the data. |
| `batch_size` | 1 | One example per step. Lowest memory use. |
| `num_layers` | 4 | LoRA is added to the last 4 layers only |
| `lora_parameters.rank` | 8 | Size of the LoRA matrices. Bigger can learn more, and is slower. |
| `lora_parameters.scale` | 20.0 | How strongly the adapter influences the output |
| `learning_rate` | 1e-5 | Default |
| `mask_prompt` | true | Only the assistant's answer counts toward the loss |
| `max_seq_length` | 2048 | Longer examples are truncated |
| `steps_per_report` | 10 | Training loss printed every 10 steps |
| `save_every` | 100 | Checkpoint written at step 100 (`0000100_adapters.safetensors`) |

### What you get

```text
adapters/support/
├── adapter_config.json            ← every setting, for reproducibility
├── adapters.safetensors           ← the final adapter (load this one)
└── 0000100_adapters.safetensors   ← checkpoint saved at step 100
```

### Our result

| Metric | Value |
| :--- | :--- |
| Training loss | ≈ **1.447** |
| Validation loss | ≈ **1.443** |

> Training and validation loss are close, so the model is **not overfitting**.
> It also means it has not learned much yet: 100 iterations is less than one
> epoch. Close losses tell you training was stable. They do not tell you the
> answers are good. For that, see [Step 9](#step-9).

> **Re-running overwrites the adapter.** Use a new `--adapter-path` (e.g.
> `adapters/support-300iters`) for every experiment you want to keep.

---

<a id="step-8"></a>
## Step 8: Compare Base vs Fine-Tuned

Ask **both** models the **same** question, formatted like the training data.

**Fine-tuned** (with the adapter):

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters/support \
  --prompt "Subject: MacBook Air screen flickering\n\nSupport ticket:\nMy MacBook Air M1 screen flickers occasionally. I have already updated the operating system. What should I do?" \
  --max-tokens 200
```

**Base** (identical command, with `--adapter-path` removed):

```bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --prompt "Subject: MacBook Air screen flickering\n\nSupport ticket:\nMy MacBook Air M1 screen flickers occasionally. I have already updated the operating system. What should I do?" \
  --max-tokens 200
```

> `mlx_lm.generate` turns the literal `\n` in `--prompt` into real line breaks,
> so the prompt matches the training format exactly.

| Fine-tuned | Base |
| :---: | :---: |
| <img src="../results/support/support-finetuned.png" alt="Fine-tuned model response" width="440"> | <img src="../results/support/support-base-model.png" alt="Base model response" width="440"> |

> **What to look for:** the fine-tuned reply should read more like a support
> agent: shorter, polite, and in the dataset's tone. The base model tends to
> write a generic how-to list. A difference in **style** is the realistic win at
> 100 iterations. Do not expect better technical accuracy.

---

<a id="step-9"></a>
## Step 9: Evaluate on the Test Set

The 139 test examples were never seen during training. Score the adapter on them:

```bash
mlx_lm.lora \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters/support \
  --data ./data/support \
  --test
```

This prints the **test loss** and **test perplexity** (lower is better). Then
take a handful of prompts from `test.jsonl`, generate answers with and without
the adapter, and read them next to the real agent answer in the same line.

> **Why this step matters.** One good-looking answer is an anecdote. The test set
> is the only data the model has **not** seen, so it is the only honest measure
> of whether training generalised.

---

<a id="commands"></a>
## Command Reference

| Command | What it does |
| :--- | :--- |
| `source .venv/bin/activate` | Activate the environment (every new terminal) |
| `mlx_lm.generate --model … --prompt "…"` | Ask the base model |
| `mlx_lm.generate --model … --adapter-path adapters/<name> --prompt "…"` | Ask a fine-tuned model |
| `python prepare_support_data.py` | Build `data/support/*.jsonl` from the Kaggle CSV |
| `mlx_lm.lora --model … --train --data <dir> --adapter-path <dir>` | Train a LoRA adapter |
| `mlx_lm.lora --model … --adapter-path <dir> --data <dir> --test` | Score an adapter on `test.jsonl` |
| `mlx_lm.chat --model … --adapter-path <dir>` | Interactive chat with an adapter |
| `mlx_lm.fuse --model … --adapter-path <dir> --save-path fused/<name>` | Merge an adapter into a standalone model |

---

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `mlx_lm.lora: command not found` | Virtual environment not active | `source .venv/bin/activate` |
| MLX installs but crashes or reports no Metal device | Intel Mac, or running under Rosetta | Use an Apple Silicon Mac with a native (arm64) Python. Check with `python -c "import platform; print(platform.machine())"`, which should print `arm64`. |
| `FileNotFoundError: …/Downloads/archive/dataset-tickets-multi-lang3-4k.csv` | Archive not unzipped into that folder | `unzip ~/Downloads/archive.zip -d ~/Downloads/archive`, or point `source` at `data/raw/customer-it-support.csv` |
| Script succeeds but `data/support/` is unchanged | `output` path in the script points at `~/llama-finetune`, not your clone | Edit `output` in `prepare_support_data.py` |
| `English usable examples` is not 1390 | A different dataset version or file | Use version 8 / the 4k file, or the copy in `data/raw/` |
| Training says *train.jsonl not found* | `--data` points at the wrong folder, or files are misnamed | The folder must contain exactly `train.jsonl` and `valid.jsonl` |
| `KeyError: 'messages'` or a JSON error during training | A malformed line, often a blank last line | Every line must be one complete JSON object |
| Out of memory / Mac becomes unresponsive | Long examples or too many layers | Keep `--batch-size 1`, lower `--num-layers`, add `--grad-checkpoint`, or lower `--max-seq-length` |
| Model download hangs or fails | Network, or Hugging Face rate limit | Re-run. It resumes from the cache. |
| Fine-tuned answer looks identical to the base | `--adapter-path` missing from `generate`, or the wrong folder | Check the path, and check the adapter file exists |
| The adapter repeats training answers word for word | Overfitting, usually too many iterations on a tiny dataset (ShopEase) | Fewer iterations, more data, watch validation loss |
| Answers are fluent but wrong | Expected at 1B parameters and 100 iterations | This is a learning project. See [Limitations](#limitations). |

### Lessons worth more than the table

> **1. Test the base model before training anything.**
> If the base model does not run, no amount of data work will fix it. If it does,
> you also have the "before" answer to compare against.

> **2. Look at the data, not only the script output.**
> `head -3 train.jsonl` takes a second and catches empty answers, wrong
> languages and broken formatting before they cost a training run.

> **3. Loss is a health check, not a quality score.**
> Close training and validation loss means training was stable. Only the
> held-out test set, and reading real answers, tells you whether the model got
> better.

---

<a id="security"></a>
## Best Practices & Licensing

1. **Never commit the base model.** It is downloaded from Hugging Face on demand.
   Committing it bloats the repo and redistributes Meta's model.

2. **Attribute the dataset.** The Kaggle dataset is **CC BY 4.0**. You may share
   the CSV and derived files, but you must credit *Tobias Bueck* and link the
   source, as the README does.

3. **Check the Llama licence before sharing adapters.** Adapters are derived from
   Llama 3.2 and fall under the
   [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).

4. **Keep adapters separate per task.** `adapters/shopease` and
   `adapters/support` share one base model. Swapping tasks means swapping a
   small file, not downloading another model.

5. **Name every experiment's adapter folder.** Re-using a path overwrites the
   previous result, along with its `adapter_config.json`.

6. **Pin the split.** `random_state=42` keeps train, valid and test identical
   across runs. Without it, test results cannot be compared between experiments.

7. **Treat generated support answers as drafts.** Never send them to a customer
   unreviewed.

---

<a id="limitations"></a>
## Known Limitations

| Limitation | Detail |
| :--- | :--- |
| **Apple Silicon only** | MLX does not run on Intel Macs, Windows or Linux |
| **ShopEase is tiny** | 7 training examples: a pipeline test, not a model |
| **Less than one epoch** | 100 iterations × batch 1 = 100 of the 1,112 support examples |
| **English only** | 2,609 non-English tickets are filtered out |
| **Small model** | 1B parameters, 4-bit: fluent, but often generic or wrong on technical detail |
| **No formal evaluation yet** | Only loss values and a side-by-side screenshot so far |
| **Hard-coded paths** | `prepare_support_data.py` assumes `~/Downloads/archive` and `~/llama-finetune` |

### Ideas for the next experiment

- Train for 1–3 full epochs (`--iters 1112` to `--iters 3336`) and watch validation loss
- Try `--num-layers 8` or `16`
- Use the 20k-row file for more English examples
- Score base vs fine-tuned answers on the full test set, not one prompt
