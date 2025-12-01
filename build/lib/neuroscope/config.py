"""Configuration dataclasses for the Neuroscope pipeline."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Parameters controlling model selection and token budget."""

    model_name: str = "gpt2"
    layer_index: int = 3
    max_seq_len: int = 128
    max_tokens_total: int = 5000


@dataclass
class ClusteringConfig:
    """Hyperparameters for neuron clustering."""

    num_clusters: int = 20
    random_state: int = 42
    max_iter: int = 300
    n_init: int = 10


@dataclass
class ExportConfig:
    """Controls the size of the exported feature map."""

    example_neurons_per_cluster: int = 10
    top_tokens_per_neuron: int = 15


__all__ = ["ModelConfig", "ClusteringConfig", "ExportConfig"]

