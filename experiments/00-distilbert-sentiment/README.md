# Warm-up: DistilBERT Sentiment Classifier

My first fine-tuning practice, run in Google Colab before the Llama LoRA experiments.

- **Task:** classify app reviews as Negative / Neutral / Positive
- **Model:** `distilbert/distilbert-base-uncased` (full fine-tuning, Hugging Face Trainer)
- **Data:** 15 hand-written sentences, repeated ×10 (150 rows), 3 epochs

## Results

| Message | Predicted | Confidence |
| :--- | :--- | :---: |
| This app is fantastic! | Positive | 90.54% |
| I am disappointed with this application. | Negative | 89.84% |
| The app was released yesterday. | Neutral | 92.91% |
| The application is wonderful and easy to use. | Positive | 86.36% |
| This app is frustrating and keeps crashing. | Negative | 90.47% |

**Limitations:** the dataset is tiny and repeated, and there is no held-out test set,
so these predictions show the pipeline works, not real-world accuracy.

Open the notebook in Colab to run it. It needs `transformers`, `datasets` and `accelerate`.
