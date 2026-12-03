"""Quantum Metric Learning (QMeL) experiments for network intrusion detection."""
from .embedding import EmbeddingConfig, make_state_fn, gram
from .metric_learning import QMeLEmbedding, FidelityClassifier, hs_cost, hs_terms
from .vqc import VQC, MODES
from .metrics import ids_metrics
