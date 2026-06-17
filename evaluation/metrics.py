"""
evaluation/metrics.py
─────────────────────
Calculates offline evaluation metrics (Precision@K, Recall@K) for the
recommendation model.

It compares the model's top-K recommendations against a "ground truth"
set of relevant items. A job is considered relevant to a student if they
share a minimum number of skills.
"""

import os
import sys
import pickle
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch_geometric.data import HeteroData

# Add project root to path to allow relative imports from other directories
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.settings import EMBEDDINGS_PATH, NODES_DATA_PATH, GRAPH_DATA_PATH, OUTPUT_DIR

# --- Configuration ---
K = 10
RELEVANCE_THRESHOLD = 3
EVALUATION_REPORT_PATH = os.path.join(OUTPUT_DIR, "evaluation_report.txt")


def load_data() -> Tuple[Dict[str, torch.Tensor], Dict[str, List[Dict[str, Any]]], HeteroData]:
    """Loads embeddings, raw node data, and the PyG graph from disk."""
    print("Loading data...")
    try:
        with open(EMBEDDINGS_PATH, "rb") as f:
            embeddings = pickle.load(f)
        with open(NODES_DATA_PATH, "rb") as f:
            nodes_data = pickle.load(f)
        # In PyTorch >= 2.6, `weights_only` defaults to True for security.
        # Since we are loading a trusted HeteroData object we created ourselves,
        # we must explicitly set it to False.
        pyg_graph = torch.load(GRAPH_DATA_PATH, weights_only=False)
    except FileNotFoundError as e:
        print(f"Error: Could not find required file: {e.filename}", file=sys.stderr)
        print("Please run the main training pipeline (main.py) first to generate output files.", file=sys.stderr)
        sys.exit(1)

    print("Data loaded successfully.")
    return embeddings, nodes_data, pyg_graph


def get_top_k_recommendations(
    student_idx: int,
    student_embs: np.ndarray,
    job_embs: np.ndarray,
    k: int
) -> Set[int]:
    """Generates top-k job recommendations for a single student using cosine similarity."""
    target_student_vector = student_embs[student_idx].reshape(1, -1)
    similarities = cosine_similarity(target_student_vector, job_embs)[0]
    # Get indices of the top-k highest scoring jobs
    top_k_indices = np.argsort(similarities)[::-1][:k]
    return set(top_k_indices.tolist())


def get_all_relevant_jobs(
    graph: HeteroData,
    threshold: int
) -> Dict[int, Set[int]]:
    """
    Calculates the set of relevant jobs for ALL students using sparse matrix multiplication.
    A job is relevant if it shares at least `threshold` skills with a student.
    Returns a dictionary mapping student_idx to a set of relevant job_indices.
    """
    print(f"Finding relevant jobs (overlap >= {threshold} skills)...")

    student_knows_rel = ("Student", "KNOWS", "Skill")
    job_requires_rel = ("Job", "REQUIRES", "Skill")

    if student_knows_rel not in graph.edge_types or job_requires_rel not in graph.edge_types:
        raise ValueError("Required edge types for relevance calculation not in graph.")

    num_students = graph["Student"].num_nodes
    num_jobs = graph["Job"].num_nodes
    num_skills = graph["Skill"].num_nodes

    student_skill_ei = graph[student_knows_rel].edge_index
    job_skill_ei = graph[job_requires_rel].edge_index

    # Create sparse adjacency matrices
    adj_student_skill = torch.sparse_coo_tensor(
        indices=student_skill_ei,
        values=torch.ones(student_skill_ei.size(1)),
        size=(num_students, num_skills)
    ).coalesce()

    adj_job_skill = torch.sparse_coo_tensor(
        indices=job_skill_ei,
        values=torch.ones(job_skill_ei.size(1)),
        size=(num_jobs, num_skills)
    ).coalesce()

    # Calculate overlap matrix: (num_students, num_jobs)
    # Each entry (i, j) is the number of shared skills between student i and job j.
    overlap_matrix = torch.sparse.mm(adj_student_skill, adj_job_skill.T).to_dense()

    relevant_jobs_map = {}
    for student_idx in range(num_students):
        # Find job indices where overlap meets the threshold
        relevant_indices = (overlap_matrix[student_idx] >= threshold).nonzero(as_tuple=True)[0]
        relevant_jobs_map[student_idx] = set(relevant_indices.tolist())

    print(f"Relevance map created for {num_students} students.")
    return relevant_jobs_map


def main():
    """
    Main function to run the evaluation.
    1. Loads data.
    2. Generates recommendations for each student.
    3. Finds all "relevant" jobs for each student based on skill overlap.
    4. Calculates Precision@K, Recall@K, and F1-Score for each student.
    5. Writes a sorted report to a file.
    """
    embeddings, nodes_data, pyg_graph = load_data()

    student_embs = embeddings["Student"].cpu().detach().numpy()
    job_embs = embeddings["Job"].cpu().detach().numpy()
    student_nodes = nodes_data["Student"]
    job_nodes = nodes_data["Job"]
    num_students = len(student_nodes)

    try:
        relevance_map = get_all_relevant_jobs(pyg_graph, RELEVANCE_THRESHOLD)
    except (ValueError, KeyError) as e:
        print(f"Error during relevance calculation: {e}", file=sys.stderr)
        print("Ensure your graph contains ('Student', 'KNOWS', 'Skill') and ('Job', 'REQUIRES', 'Skill') edges.", file=sys.stderr)
        sys.exit(1)

    student_results = []
    print(f"Calculating Precision@{K} and Recall@{K} for {num_students} Students...")

    for student_idx in range(num_students):
        student_name = student_nodes[student_idx].get("name", f"Unknown Student")
        recommended_jobs = get_top_k_recommendations(student_idx, student_embs, job_embs, k=K)
        relevant_jobs = relevance_map.get(student_idx, set())
        hits = recommended_jobs.intersection(relevant_jobs)

        precision = len(hits) / K if K > 0 else 0.0
        recall = len(hits) / len(relevant_jobs) if len(relevant_jobs) > 0 else 0.0

        # Calculate F1 score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        hit_job_titles = {f'"{job_nodes[j_idx]["title"]}" (ID: {j_idx})' for j_idx in hits}

        student_results.append({
            "student_idx": student_idx,
            "student_name": student_name,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "hits": len(hits),
            "total_relevant": len(relevant_jobs),
            "hit_job_titles": sorted(list(hit_job_titles)),
        })

    # Sort results by F1, then Precision, then Recall in descending order
    student_results.sort(key=lambda x: (x['f1_score'], x['precision'], x['recall']), reverse=True)

    # Calculate overall averages
    all_precisions = [res['precision'] for res in student_results]
    all_recalls = [res['recall'] for res in student_results]
    avg_precision = np.mean(all_precisions) if all_precisions else 0.0
    avg_recall = np.mean(all_recalls) if all_recalls else 0.0

    # Write report to file
    with open(EVALUATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("="*80 + "\n")
        f.write(f"Evaluation Report: Precision@{K} & Recall@{K}\n")
        f.write(f"A job is 'relevant' if it shares >= {RELEVANCE_THRESHOLD} skills with the student.\n")
        f.write("Results are sorted by F1-Score, then Precision, then Recall.\n")
        f.write("="*80 + "\n\n")

        for res in student_results:
            f.write(f"Student: {res['student_name']} (ID: {res['student_idx']})\n")
            f.write(f"  - F1-Score:    {res['f1_score']:.4f}\n")
            f.write(f"  - Precision@{K}: {res['precision']:.4f}\n")
            f.write(f"  - Recall@{K}:    {res['recall']:.4f}  ({res['hits']} hits / {res['total_relevant']} total relevant jobs)\n")
            f.write(f"  - Relevant Jobs Found in Top {K}: {res['hits']}\n")
            if res['hit_job_titles']:
                for title in res['hit_job_titles']:
                    f.write(f"    - {title}\n")
            else:
                f.write("    - (None)\n")
            f.write("-" * 40 + "\n")

        f.write("\n" + "="*80 + "\n")
        f.write("Overall Average Metrics\n")
        f.write("="*80 + "\n")
        f.write(f"  - Average Precision@{K}: {avg_precision:.4f}\n")
        f.write(f"  - Average Recall@{K}:    {avg_recall:.4f}\n")
        f.write("="*80 + "\n")

    print(f"\nEvaluation report saved to: {EVALUATION_REPORT_PATH}")


if __name__ == "__main__":
    main()