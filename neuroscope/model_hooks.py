"""Model loading and layer activation collection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .config import ModelConfig


@dataclass
class ActivationDataset:
    """Holds token-level activations for downstream clustering."""

    activations: torch.Tensor  # shape: (num_tokens, hidden_size)
    tokens: List[str]
    token_ids: List[int]
    source_indices: List[int]
    token_positions: List[int]
    texts: List[str]

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def num_neurons(self) -> int:
        return self.activations.shape[1] if self.activations.ndim == 2 else 0


def load_model_and_tokenizer(model_cfg: ModelConfig) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal language model and tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_cfg.model_name)
    model.eval()
    return model, tokenizer


def collect_layer_activations(
    texts: Sequence[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    model_cfg: ModelConfig,
) -> ActivationDataset:
    """
    Run the corpus through the model and gather hidden states from the target layer.
    """

    if not texts:
        raise ValueError("No texts provided for activation collection.")

    num_layers = getattr(model.config, "n_layer", None)
    if num_layers is None:
        raise ValueError("Model config does not expose `n_layer`; unsupported architecture.")
    if not 0 <= model_cfg.layer_index < num_layers:
        raise ValueError(f"layer_index {model_cfg.layer_index} is outside valid range [0, {num_layers - 1}].")

    device = next(model.parameters()).device
    collected_activations: List[torch.Tensor] = []
    tokens: List[str] = []
    token_ids: List[int] = []
    source_indices: List[int] = []
    token_positions: List[int] = []

    total_tokens = 0
    budget = model_cfg.max_tokens_total

    for text_idx, text in enumerate(texts):
        if total_tokens >= budget:
            break

        encoded = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=model_cfg.max_seq_len,
        )
        seq_len = encoded["input_ids"].shape[-1]
        if seq_len == 0:
            continue

        allowed = min(seq_len, budget - total_tokens)
        if allowed <= 0:
            break
        if allowed < seq_len:
            encoded = {k: v[:, :allowed] for k, v in encoded.items()}
            seq_len = allowed

        token_id_list = encoded["input_ids"][0].tolist()
        token_strs = tokenizer.convert_ids_to_tokens(token_id_list)

        encoded_on_device = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded_on_device, output_hidden_states=True, use_cache=False)

        hidden_states = outputs.hidden_states
        target_layer = model_cfg.layer_index + 1  # +1 because hidden_states[0] is embeddings
        if target_layer >= len(hidden_states):
            raise ValueError("Target layer not found in hidden states output.")

        layer_activations = hidden_states[target_layer][0].detach().cpu()
        collected_activations.append(layer_activations)

        tokens.extend(token_strs)
        token_ids.extend(token_id_list)
        source_indices.extend([text_idx] * seq_len)
        token_positions.extend(list(range(seq_len)))

        total_tokens += seq_len

    if not collected_activations:
        raise RuntimeError("No activations were collected. Check corpus and configuration.")

    activations = torch.cat(collected_activations, dim=0)
    return ActivationDataset(
        activations=activations,
        tokens=tokens,
        token_ids=token_ids,
        source_indices=source_indices,
        token_positions=token_positions,
        texts=list(texts),
    )


__all__ = ["ActivationDataset", "collect_layer_activations", "load_model_and_tokenizer"]

