"""Deep-learning model: a pre-trained BERT fine-tuned with a multi-label head.

Default backbone is BERT-small (4 layers, 512 hidden, ~29M parameters): titles are
short, the dataset is small, and the saved weights (fp16, ~58 MB) stay under
GitHub's 100 MB file limit and are cheap to serve. Any Hugging Face encoder can be
used instead through ``model_name``.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from so_tagger.labels import LabelSpace
from so_tagger.metrics import evaluate, tune_threshold
from so_tagger.models.base import TagModel

DEFAULT_BACKBONE = "google/bert_uncased_L-4_H-512_A-8"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BertTagger(TagModel):
    model_type = "bert"

    def __init__(
        self,
        label_space: LabelSpace,
        threshold: float = 0.5,
        model_name: str = DEFAULT_BACKBONE,
        max_length: int = 48,
        model=None,
        tokenizer=None,
    ):
        super().__init__(label_space, threshold)
        self.max_length = max_length
        self.device = pick_device()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(label_space),
            problem_type="multi_label_classification",  # sigmoid + BCE loss
            id2label=dict(enumerate(label_space.classes)),
            label2id={tag: i for i, tag in enumerate(label_space.classes)},
            ignore_mismatched_sizes=True,  # backbone may ship its own head of another size
        )
        self.model.float().to(self.device)

    def _tokenize(self, titles: Sequence[str]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer(
            list(titles),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {key: value.to(self.device) for key, value in batch.items()}

    def fit(
        self,
        train_titles: Sequence[str],
        y_train: np.ndarray,
        val_titles: Sequence[str],
        y_val: np.ndarray,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 1e-4,
        head_lr: float = 3e-3,
        weight_decay: float = 0.01,
        patience: int = 5,
        seed: int = 42,
    ) -> list[dict[str, float]]:
        """Fine-tune with early stopping on validation micro-F1; keeps the best epoch's weights.

        With ~2 positive tags out of 50, a freshly initialised head first collapses to
        "predict every tag's base rate" and stays stuck there for many epochs. Two
        standard fixes avoid it: the head's bias starts at the log-odds of each tag's
        train frequency, and the head learns faster (``head_lr``) than the pre-trained
        encoder (``lr``).
        """
        set_seed(seed)
        train_titles = list(train_titles)
        labels = torch.tensor(y_train, dtype=torch.float32)
        steps_per_epoch = -(-len(train_titles) // batch_size)
        total_steps = epochs * steps_per_epoch
        warmup_steps = int(0.1 * total_steps)

        head = self.model.classifier
        prior = labels.mean(dim=0).clamp(1e-4, 1 - 1e-4)
        with torch.no_grad():
            head.bias.copy_(torch.log(prior / (1 - prior)).to(self.device))
        head_ids = {id(p) for p in head.parameters()}
        encoder_params = [p for p in self.model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": encoder_params, "lr": lr}, {"params": head.parameters(), "lr": head_lr}],
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: min((step + 1) / max(warmup_steps, 1), (total_steps - step) / total_steps),
        )

        history: list[dict[str, float]] = []
        best_f1, best_state, epochs_without_gain = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            order = torch.randperm(len(train_titles)).tolist()
            running_loss = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                inputs = self._tokenize([train_titles[i] for i in idx])
                outputs = self.model(**inputs, labels=labels[idx].to(self.device))
                outputs.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                running_loss += outputs.loss.item() * len(idx)

            val_proba = self.predict_proba(val_titles)
            val_scores = evaluate(y_val, val_proba, tune_threshold(y_val, val_proba))
            history.append(
                {"epoch": epoch, "train_loss": round(running_loss / len(order), 4), **val_scores}
            )
            print(
                f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  "
                f"val f1_micro {val_scores['f1_micro']:.4f}"
            )

            if val_scores["f1_micro"] > best_f1:
                best_f1, epochs_without_gain = val_scores["f1_micro"], 0
                best_state = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                )
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= patience:
                    print(f"early stopping at epoch {epoch}")
                    break

        self.model.load_state_dict(best_state)
        return history

    @torch.no_grad()
    def predict_proba(self, titles: Sequence[str], batch_size: int = 128) -> np.ndarray:
        self.model.eval()
        titles = list(titles)
        chunks = []
        for start in range(0, len(titles), batch_size):
            logits = self.model(**self._tokenize(titles[start : start + batch_size])).logits
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(self.label_space)))

    def _save_weights(self, directory: Path) -> None:
        # fp16 halves the file size with no measurable effect on predictions;
        # weights are cast back to fp32 when loading.
        half_model = copy.deepcopy(self.model).half()
        half_model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    @classmethod
    def _load(cls, directory: Path, label_space: LabelSpace, threshold: float) -> BertTagger:
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        tokenizer = AutoTokenizer.from_pretrained(directory)
        return cls(label_space, threshold, model=model, tokenizer=tokenizer)
