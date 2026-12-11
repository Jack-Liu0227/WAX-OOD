"""LLM-Prop's T5 regression head and text-based RegressionModel adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import Prediction, RegressionModel


class T5Predictor(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        base_model_output_size: int = 512,
        n_classes: int = 1,
        drop_rate: float = 0.2,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be 'cls' or 'mean'")
        self.model = base_model
        self.pooling = pooling
        self.linear_regressor = nn.Sequential(
            nn.Dropout(drop_rate), nn.Linear(base_model_output_size, n_classes)
        )

    def forward(self, input_ids: torch.Tensor, attention_masks: torch.Tensor):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_masks).last_hidden_state
        if self.pooling == "cls":
            embedding = hidden[:, 0, :]
        else:
            mask = attention_masks.unsqueeze(-1).to(hidden.dtype)
            embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return embedding, self.linear_regressor(embedding)


class LLMPropRegressor(RegressionModel):
    """Fine-tune a T5 encoder with ``T5Predictor`` over explicit text columns."""

    numeric = False

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        super().__init__(name, parameters, seed)
        text_columns = parameters.get("text_columns")
        if (
            not isinstance(text_columns, (list, tuple))
            or not text_columns
            or any(not isinstance(col, str) or not col.strip() for col in text_columns)
            or len(set(text_columns)) != len(text_columns)
        ):
            raise ValueError("LLMProp requires non-empty unique text_columns")
        self.text_columns = tuple(str(col) for col in text_columns)
        self.pretrained_model_name = str(
            parameters.get("pretrained_model_name", "google/t5-v1_1-small")
        )
        self.pooling = str(parameters.get("pooling", "mean"))
        self.drop_rate = float(parameters.get("drop_rate", 0.2))
        self.max_length = int(parameters.get("max_length", 256))
        self.epochs = int(parameters.get("epochs", 15))
        self.batch_size = int(parameters.get("batch_size", 16))
        self.learning_rate = float(parameters.get("learning_rate", 3e-4))
        self.weight_decay = float(parameters.get("weight_decay", 1e-2))
        self.freeze_encoder = bool(parameters.get("freeze_encoder", False))
        self.local_files_only = bool(parameters.get("local_files_only", False))
        self.device_preference = str(parameters.get("device", "auto"))

        if self.max_length < 4 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("max_length >= 4, epochs >= 1, and batch_size >= 1 are required")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")

        self.tokenizer: Any = None
        self.predictor: T5Predictor | None = None
        self.target_mean = 0.0
        self.target_scale = 1.0

    def _extract_texts(self, x: pd.DataFrame, *, fitting: bool = False) -> list[str]:
        self._inputs(x, fitting=fitting)
        missing = [col for col in self.text_columns if col not in x.columns]
        if missing:
            raise ValueError(f"LLMProp input is missing configured text columns: {missing}")
        texts: list[str] = []
        for _, row in x.loc[:, list(self.text_columns)].iterrows():
            parts: list[str] = []
            for col in self.text_columns:
                value = row[col]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"LLMProp text column '{col}' must contain non-empty strings")
                parts.append(value.strip())
            texts.append(" | ".join(parts))
        return texts

    def _resolve_device(self) -> torch.device:
        if self.device_preference == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device_preference)

    def _build_backbone(self):
        from transformers import AutoConfig, AutoTokenizer, T5EncoderModel

        tokenizer = AutoTokenizer.from_pretrained(
            self.pretrained_model_name, local_files_only=self.local_files_only
        )
        config = AutoConfig.from_pretrained(
            self.pretrained_model_name, local_files_only=self.local_files_only
        )
        encoder = T5EncoderModel.from_pretrained(
            self.pretrained_model_name, config=config, local_files_only=self.local_files_only
        )
        hidden_size = int(getattr(config, "d_model", getattr(config, "hidden_size", 512)))
        return tokenizer, encoder, hidden_size

    def _tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> LLMPropRegressor:
        self._training(x, y, sample_ids)
        texts = self._extract_texts(x, fitting=True)
        targets = np.asarray(y, dtype=float).reshape(-1)
        self.target_mean = float(np.mean(targets))
        std = float(np.std(targets, ddof=1)) if len(targets) > 1 else 1.0
        self.target_scale = std if np.isfinite(std) and std > 0 else 1.0
        scaled_targets = (targets - self.target_mean) / self.target_scale

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.tokenizer, encoder, hidden_size = self._build_backbone()
        if self.freeze_encoder:
            for param in encoder.parameters():
                param.requires_grad = False
        predictor = T5Predictor(
            encoder,
            base_model_output_size=hidden_size,
            n_classes=1,
            drop_rate=self.drop_rate,
            pooling=self.pooling,
        )
        device = self._resolve_device()
        predictor.to(device)
        input_ids, attention_mask = self._tokenize(texts)
        target_tensor = torch.tensor(scaled_targets, dtype=torch.float32).unsqueeze(-1)
        dataset = TensorDataset(input_ids, attention_mask, target_tensor)
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, generator=generator
        )

        trainable = [param for param in predictor.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()

        predictor.train()
        for _ in range(self.epochs):
            for batch_ids, batch_mask, batch_y in loader:
                batch_ids = batch_ids.to(device)
                batch_mask = batch_mask.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                _, output = predictor(batch_ids, batch_mask)
                loss = loss_fn(output, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()

        predictor.to("cpu")
        predictor.eval()
        self.predictor = predictor
        self.training_metadata["llmprop"] = {
            "pretrained_model_name": self.pretrained_model_name,
            "text_columns": list(self.text_columns),
            "pooling": self.pooling,
            "epochs": self.epochs,
        }
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        if self.predictor is None or self.tokenizer is None:
            raise RuntimeError("LLMPropRegressor must be fitted before prediction")
        texts = self._extract_texts(x)
        device = self._resolve_device()
        self.predictor.to(device)
        self.predictor.eval()
        input_ids, attention_mask = self._tokenize(texts)
        outputs: list[np.ndarray] = []
        try:
            with torch.no_grad():
                for start in range(0, len(texts), self.batch_size):
                    end = start + self.batch_size
                    _, batch_pred = self.predictor(
                        input_ids[start:end].to(device),
                        attention_mask[start:end].to(device),
                    )
                    outputs.append(batch_pred.squeeze(-1).detach().cpu().numpy())
        finally:
            self.predictor.to("cpu")
        scaled = np.concatenate(outputs, axis=0).astype(float)
        mean = scaled * self.target_scale + self.target_mean
        return Prediction(mean.reshape(-1), None, "unavailable")
