"""
evaluation/job_metrics.py
─────────────────────────
Calculates offline evaluation metrics (Precision@K, Recall@K) for the
recommendation model from a job-centric perspective.

It compares the model's top-K student recommendations for each job against a
"ground truth" set of relevant students. A student is considered relevant to a
job if they share a minimum number of skills.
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
EVALUATION_REPORT_PATH = os.path.join(OUTPUT_DIR, "job_evaluation_report.txt")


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


def get_top_k_student_recommendations(
    job_idx: int,
    job_embs: np.ndarray,
    student_embs: np.ndarray,
    k: int
) -> Set[int]:
    """Generates top-k student recommendations for a single job using cosine similarity."""
    target_job_vector = job_embs[job_idx].reshape(1, -1)
    similarities = cosine_similarity(target_job_vector, student_embs)[0]
    # Get indices of the top-k highest scoring students
    top_k_indices = np.argsort(similarities)[::-1][:k]
    return set(top_k_indices.tolist())


def get_all_relevant_students(
    graph: HeteroData,
    threshold: int
) -> Dict[int, Set[int]]:
    """
    Calculates the set of relevant students for ALL jobs using sparse matrix multiplication.
    A student is relevant if they share at least `threshold` skills with a job.
    Returns a dictionary mapping job_idx to a set of relevant student_indices.
    """
    print(f"Finding relevant students (overlap >= {threshold} skills)...")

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

    relevant_students_map = {}
    for job_idx in range(num_jobs):
        # Find student indices where overlap meets the threshold (by looking at the column)
        relevant_indices = (overlap_matrix[:, job_idx] >= threshold).nonzero(as_tuple=True)[0]
        relevant_students_map[job_idx] = set(relevant_indices.tolist())

    print(f"Relevance map created for {num_jobs} jobs.")
    return relevant_students_map


def main():
    """
    Main function to run the job-centric evaluation.
    1. Loads data.
    2. Generates student recommendations for each job.
    3. Finds all "relevant" students for each job based on skill overlap.
    4. Calculates Precision@K, Recall@K, and F1-Score for each job.
    5. Writes a sorted report to a file.
    """
    embeddings, nodes_data, pyg_graph = load_data()

    student_embs = embeddings["Student"].cpu().detach().numpy()
    job_embs = embeddings["Job"].cpu().detach().numpy()
    student_nodes = nodes_data["Student"]
    job_nodes = nodes_data["Job"]
    num_jobs = len(job_nodes)

    try:
        relevance_map = get_all_relevant_students(pyg_graph, RELEVANCE_THRESHOLD)
    except (ValueError, KeyError) as e:
        print(f"Error during relevance calculation: {e}", file=sys.stderr)
        print("Ensure your graph contains ('Student', 'KNOWS', 'Skill') and ('Job', 'REQUIRES', 'Skill') edges.", file=sys.stderr)
        sys.exit(1)

    job_results = []
    print(f"Calculating Precision@{K} and Recall@{K} for {num_jobs} Jobs...")

    for job_idx in range(num_jobs):
        job_title = job_nodes[job_idx].get("title", f"Unknown Job")
        recommended_students = get_top_k_student_recommendations(job_idx, job_embs, student_embs, k=K)
        relevant_students = relevance_map.get(job_idx, set())
        hits = recommended_students.intersection(relevant_students)

        precision = len(hits) / K if K > 0 else 0.0
        recall = len(hits) / len(relevant_students) if len(relevant_students) > 0 else 0.0

        # Calculate F1 score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        hit_student_names = {f'"{student_nodes[s_idx]["name"]}" (ID: {s_idx})' for s_idx in hits}

        job_results.append({
            "job_idx": job_idx,
            "job_title": job_title,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "hits": len(hits),
            "total_relevant": len(relevant_students),
            "hit_student_names": sorted(list(hit_student_names)),
        })

    # Sort results by F1, then Precision, then Recall in descending order
    job_results.sort(key=lambda x: (x['f1_score'], x['precision'], x['recall']), reverse=True)

    # --- Calculate Averages ---
    def calculate_avg_metrics(results_list):
        if not results_list:
            return 0.0, 0.0, 0.0
        avg_f1 = np.mean([res['f1_score'] for res in results_list])
        avg_precision = np.mean([res['precision'] for res in results_list])
        avg_recall = np.mean([res['recall'] for res in results_list])
        return avg_f1, avg_precision, avg_recall

    # 1. Overall average (all jobs)
    avg_f1_all, avg_precision_all, avg_recall_all = calculate_avg_metrics(job_results)

    # 2. Averages for jobs with non-zero F1 score
    non_zero_results = [res for res in job_results if res['f1_score'] > 0]
    avg_f1_non_zero, avg_precision_non_zero, avg_recall_non_zero = calculate_avg_metrics(non_zero_results)

    # 3. Averages for top N jobs with non-zero F1
    avg_f1_top10, avg_precision_top10, avg_recall_top10 = calculate_avg_metrics(non_zero_results[:10])
    avg_f1_top50, avg_precision_top50, avg_recall_top50 = calculate_avg_metrics(non_zero_results[:50])

    # Write report to file
    with open(EVALUATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("="*80 + "\n")
        f.write(f"Job-Centric Evaluation Report: Precision@{K} & Recall@{K}\n")
        f.write(f"A student is 'relevant' if they share >= {RELEVANCE_THRESHOLD} skills with the job.\n")
        f.write("Results are sorted by F1-Score, then Precision, then Recall.\n")
        f.write("="*80 + "\n\n")

        for res in job_results:
            f.write(f"Job: \"{res['job_title']}\" (ID: {res['job_idx']})\n")
            f.write(f"  - F1-Score:    {res['f1_score']:.4f}\n")
            f.write(f"  - Precision@{K}: {res['precision']:.4f}\n")
            f.write(f"  - Recall@{K}:    {res['recall']:.4f}  ({res['hits']} hits / {res['total_relevant']} total relevant students)\n")
            f.write(f"  - Relevant Students Found in Top {K}: {res['hits']}\n")
            if res['hit_student_names']:
                for name in res['hit_student_names']:
                    f.write(f"    - {name}\n")
            else:
                f.write("    - (None)\n")
            f.write("-" * 40 + "\n")

        f.write("\n" + "="*80 + "\n")
        f.write("Overall Average Metrics\n")
        f.write("="*80 + "\n")

        # Overall (all jobs)
        f.write(f"\n--- Overall (all {len(job_results)} jobs) ---\n")
        f.write(f"  - Average F1-Score:      {avg_f1_all:.4f}\n")
        f.write(f"  - Average Precision@{K}:   {avg_precision_all:.4f}\n")
        f.write(f"  - Average Recall@{K}:      {avg_recall_all:.4f}\n")

        # All non-zero
        if non_zero_results:
            f.write(f"\n--- For {len(non_zero_results)} jobs with hits (F1 > 0) ---\n")
            f.write(f"  - Average F1-Score:      {avg_f1_non_zero:.4f}\n")
            f.write(f"  - Average Precision@{K}:   {avg_precision_non_zero:.4f}\n")
            f.write(f"  - Average Recall@{K}:      {avg_recall_non_zero:.4f}\n")

        # Top 50 non-zero
        if len(non_zero_results) > 10:  # Only show if meaningful
            f.write(f"\n--- For Top 50 jobs with hits (or fewer if less than 50 total) ---\n")
            f.write(f"  - Average F1-Score:      {avg_f1_top50:.4f}\n")
            f.write(f"  - Average Precision@{K}:   {avg_precision_top50:.4f}\n")
            f.write(f"  - Average Recall@{K}:      {avg_recall_top50:.4f}\n")

        # Top 10 non-zero
        if non_zero_results:
            f.write(f"\n--- For Top 10 jobs with hits (or fewer if less than 10 total) ---\n")
            f.write(f"  - Average F1-Score:      {avg_f1_top10:.4f}\n")
            f.write(f"  - Average Precision@{K}:   {avg_precision_top10:.4f}\n")
            f.write(f"  - Average Recall@{K}:      {avg_recall_top10:.4f}\n")

        f.write("="*80 + "\n")

    print(f"\nJob evaluation report saved to: {EVALUATION_REPORT_PATH}")


if __name__ == "__main__":
    main()