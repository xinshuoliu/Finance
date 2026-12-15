"""Local merchant classifier: a fine-tuned DistilBERT in front of the Claude call.

Sits between the rules and the LLM in the cascade. It is trained on labelled
merchants (``ai/train_classifier.py``) and answers only when its softmax
confidence clears a threshold; everything else falls through to Claude. The
point is cost and latency: a local forward pass on a short string is free and
takes milliseconds, so every merchant it resolves is one the API never sees.

PyTorch and transformers are optional dependencies (``requirements-ml.txt``).
They are imported lazily, so the Streamlit app and the rest of the AI layer
work without them; ``load_classifier()`` simply returns None.
"""

import json
import random
import time
from pathlib import Path

from ai.config import CATEGORIES, PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "models" / "classifier"
BASE_MODEL = "distilbert-base-multilingual-cased"  # French + English merchant strings
MAX_LENGTH = 32  # a normalized merchant key is a handful of word pieces
CLASSIFIER_THRESHOLD = 0.80  # below this the merchant falls through to Claude
LABEL_FILE = "labels.json"


def ml_available() -> bool:
    """True when torch and transformers can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class MerchantClassifier:
    """Fine-tuned DistilBERT that maps a merchant key to one of CATEGORIES."""

    def __init__(self, model, tokenizer, categories: list[str] | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.categories = categories or list(CATEGORIES)
        self.model.eval()

    # -- training -----------------------------------------------------------

    @classmethod
    def fit(
        cls,
        keys: list[str],
        categories: list[str],
        epochs: int = 8,
        batch_size: int = 16,
        lr: float = 5e-5,
        seed: int = 42,
        base_model: str = BASE_MODEL,
        progress=None,
    ) -> "MerchantClassifier":
        """Fine-tune the base model on (merchant key, category) pairs."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        if len(keys) != len(categories) or not keys:
            raise ValueError("keys and categories must be non-empty and the same length")

        random.seed(seed)
        torch.manual_seed(seed)
        label_to_id = {c: i for i, c in enumerate(CATEGORIES)}
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model,
            num_labels=len(CATEGORIES),
            id2label=dict(enumerate(CATEGORIES)),
            label2id=label_to_id,
        )

        targets = torch.tensor([label_to_id[c] for c in categories])
        steps_per_epoch = (len(keys) + batch_size - 1) // batch_size
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * steps_per_epoch * epochs), steps_per_epoch * epochs
        )

        model.train()
        order = list(range(len(keys)))
        for epoch in range(epochs):
            random.shuffle(order)
            total_loss = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                batch = tokenizer(
                    [keys[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                loss = model(**batch, labels=targets[idx]).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item() * len(idx)
            if progress:
                progress(epoch + 1, epochs, total_loss / len(keys))
        return cls(model, tokenizer)

    # -- inference ----------------------------------------------------------

    def predict(self, keys: list[str], batch_size: int = 64) -> list[tuple[str, float]]:
        """(category, softmax confidence) for each key, in order."""
        import torch

        out: list[tuple[str, float]] = []
        with torch.no_grad():
            for start in range(0, len(keys), batch_size):
                batch = self.tokenizer(
                    keys[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                probs = torch.softmax(self.model(**batch).logits, dim=-1)
                confidence, index = probs.max(dim=-1)
                out.extend(
                    (self.categories[i], float(c)) for c, i in zip(confidence.tolist(), index.tolist())
                )
        return out

    def timed_predict(self, keys: list[str]) -> tuple[list[tuple[str, float]], float]:
        """Predictions plus the mean per-key latency in milliseconds."""
        start = time.perf_counter()
        predictions = self.predict(keys)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return predictions, elapsed_ms / max(1, len(keys))

    # -- persistence --------------------------------------------------------

    def save(self, path: Path = MODEL_DIR) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / LABEL_FILE).write_text(json.dumps(self.categories, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_DIR) -> "MerchantClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        categories = json.loads((path / LABEL_FILE).read_text(encoding="utf-8"))
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, AutoTokenizer.from_pretrained(path), categories)


def load_classifier(path: Path = MODEL_DIR) -> MerchantClassifier | None:
    """The saved classifier, or None when torch is missing or no model is trained."""
    if not ml_available() or not (path / LABEL_FILE).exists():
        return None
    try:
        return MerchantClassifier.load(path)
    except Exception:
        return None
