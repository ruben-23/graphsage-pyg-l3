"""
Central configuration for the GraphSAGE training pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional


# ── Neo4j ────────────────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "Test1234"

# ── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL   = "http://localhost:11434"
OLLAMA_MODEL      = "qwen3-embedding:8b"
EMBEDDING_DIM     = 768          # Output dimension for the embedding model.

# ── Feature dimensions ───────────────────────────────────────────────────────
STRUCTURED_DIM: dict[str, int] = {
    "Student":   3,   # graduation_year, current_year_of_study (normalised), degree_level_enc
    "Job":       4,   # salary (norm), remote, experience_level_enc, job_type_enc
    # "Company":   1,   # size_enc
    "Skill":     2,   # layer_norm, type_enc
    "Occupation":2,   # layer_norm, type_enc
    "Project":   0,
    "Course":    0,
    "Diploma":   0,
}

# Final feature dim per node type = EMBEDDING_DIM + STRUCTURED_DIM[type]
def feature_dim(node_type: str) -> int:
    return EMBEDDING_DIM + STRUCTURED_DIM.get(node_type, 0)


# ── GraphSAGE ────────────────────────────────────────────────────────────────
@dataclass
class GraphSAGEConfig:
    hidden_channels:   int   = 32
    out_channels:      int   = 16
    num_layers:        int   = 2
    dropout:           float = 0.5
    aggregator:        str   = "mean"       # mean | lstm | max
    # Which node types to produce embeddings for
    target_node_types: List[str] = field(default_factory=lambda: [
        "Student", "Job", "Skill", "Occupation", "Company",
        "Project", "Course", "Diploma",
    ])


# ── Training ─────────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    epochs:        int   = 200
    lr:            float = 1e-3
    weight_decay:  float = 5e-3
    val_ratio:     float = 0.15
    test_ratio:    float = 0.15
    batch_size:    int   = 16
    num_neighbors: List[int] = field(default_factory=lambda: [10, 2])
    patience:      int   = 60          # early-stopping
    seed:          int   = 42
    device:        str   = "cpu"       # "cuda" if available


# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR        = "outputs"
CHECKPOINT_PATH   = f"{OUTPUT_DIR}/best_model.pt"
EMBEDDINGS_PATH   = f"{OUTPUT_DIR}/embeddings.pkl"
PLOTS_DIR         = f"{OUTPUT_DIR}/plots"