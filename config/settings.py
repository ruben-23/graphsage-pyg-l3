"""
Central configuration for the GraphSAGE training pipeline.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union


# ── Neo4j ────────────────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "Test1234"

# ── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL   = "http://localhost:11434"
OLLAMA_MODEL      = "qwen3-embedding:8b"
EMBEDDING_DIM     = 256          # Output dimension for the embedding model.

# ── Feature dimensions ───────────────────────────────────────────────────────
STRUCTURED_DIM: dict[str, int] = {
    "Student":   3,   # graduation_year, current_year_of_study (normalised), degree_level_enc
    "Job":       4,   # salary (norm), remote, experience_level_enc, job_type_enc
    "Company":   1,   # size_enc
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
    hidden_channels:   int   = 128
    out_channels:      int   = 64
    num_layers:        int   = 2
    dropout:           float = 0.2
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
    lr:            float = 5e-4
    weight_decay:  float = 1e-3  
    val_ratio:     float = 0.15
    test_ratio:    float = 0.15
    batch_size:    int   = 512
    # num_neighbors: List[int] = field(default_factory=lambda: [8, 5])
    num_hard_neg_samples: int = 5 # Number of candidates for hard negative mining

    # ── UPDATED: Asymmetric Neighborhood Sampling ──
    num_neighbors: Union[List[int], Dict[Tuple[str, str, str], List[int]]] = field(
        default_factory=lambda: {
        # 1. MEGA-HUBS (Power-law distributed)
        # Throttled to prevent "Python" or "Excel" from exploding the computation graph
        ("Skill", "rev_KNOWS", "Student"): [5, 3],
        ("Skill", "rev_REQUIRES", "Job"): [5, 3],
        ("Skill", "rev_BUILT_WITH", "Project"): [5, 3],
        ("Skill", "rev_COVERS", "Course"): [5, 3],
        ("Skill", "rev_CERTIFIES", "Diploma"): [5, 3],

        # 2. DENSE FORWARD EDGES
        # Jobs require many skills (avg ~22). We want to capture a good chunk of them.
        ("Job", "REQUIRES", "Skill"): [15, 10],
        # Students know moderate amounts of skills (avg ~6.6)
        ("Student", "KNOWS", "Skill"): [10, 5],

        # 3. SPARSE / EXACT RELATIONS (Take all)
        # These relations average 1-3 edges. We use -1 to pull ALL neighbors.
        # (If your framework doesn't support -1, use [10, 10] to safely grab everything).
        ("Company", "POSTS", "Job"): [20, 10],
        ("Job", "rev_POSTS", "Company"): [20, 10], # A job belongs to 1 company
        
        ("Student", "CREATED", "Project"): [-1, -1],
        ("Project", "rev_CREATED", "Student"): [-1, -1], # A project usually has 1-2 creators
        
        ("Student", "COMPLETED", "Course"): [-1, -1],
        ("Course", "rev_COMPLETED", "Student"): [-1, -1],
        
        ("Student", "EARNED", "Diploma"): [-1, -1],
        ("Diploma", "rev_EARNED", "Student"): [-1, -1],
        
        ("Project", "BUILT_WITH", "Skill"): [5, 5], # Avg ~3.6
        ("Course", "COVERS", "Skill"): [5, 5],      # Avg ~2.1
        ("Diploma", "CERTIFIES", "Skill"): [5, 5],  # Avg ~2.0
    }
    )



    patience:      int   = 60          # early-stopping
    seed:          int   = 42
    device:        str   = "cpu"       # "cuda" if available


# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR        = "outputs"
CHECKPOINT_PATH   = f"{OUTPUT_DIR}/best_model.pt"
EMBEDDINGS_PATH   = f"{OUTPUT_DIR}/embeddings.pkl"
NODES_DATA_PATH   = f"{OUTPUT_DIR}/nodes_data.pkl"
GRAPH_DATA_PATH   = f"{OUTPUT_DIR}/pyg_graph.pt"
PLOTS_DIR         = f"{OUTPUT_DIR}/plots"