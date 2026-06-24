"""
training/trainer.py
────────────────────
Self-supervised link-prediction trainer for HeteroGraphSAGE.

Objective
---------
For each relation type, sample positive (real) edges and
negative (random) edges.  Train with binary cross-entropy
so the model learns to produce embeddings where connected
nodes are closer than random ones.
"""

from __future__ import annotations

import copy
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import negative_sampling

from models.graphsage import HeteroGraphSAGE
from config.settings import GraphSAGEConfig, TrainingConfig, CHECKPOINT_PATH

log = logging.getLogger(__name__)


def create_proxy_edges(
    data: HeteroData,
    src_type: str,
    via_type: str,
    dst_type: str,
    src_rel: tuple,
    dst_rel: tuple,
    top_k: int = 10,
) -> dict:
    """
    Creates proxy edges between src_type and dst_type based on shared neighbors
    of via_type. Instead of a raw overlap threshold, this implementation finds
    the top_k dst nodes for each src node based on a normalized overlap score.

    The overlap score is normalized by the number of connections the source node has,
    e.g., overlap_ratio = shared_skills / student_skill_count.

    e.g., (Student)-[KNOWS]->(Skill)<-[REQUIRES]-(Job)
    """
    log.info(
        "Creating proxy edges: (%s) -> (%s) -> (%s) using top_k=%d per source",
        src_type, via_type, dst_type, top_k
    )

    if src_rel not in data.edge_types or dst_rel not in data.edge_types:
        log.warning("Source or destination relation for proxy edges not in graph. Skipping.")
        return {}

    num_src, num_via, num_dst = data[src_type].num_nodes, data[via_type].num_nodes, data[dst_type].num_nodes
    src_via_ei = data[src_rel].edge_index
    dst_via_ei = data[dst_rel].edge_index

    # Adjacency matrix for source-via (e.g., Student-KNOWS-Skill)
    adj_src_via = torch.sparse_coo_tensor(
        indices=src_via_ei, values=torch.ones(src_via_ei.size(1)), size=(num_src, num_via)
    ).coalesce()

    # Adjacency matrix for destination-via (e.g., Job-REQUIRES-Skill)
    adj_dst_via = torch.sparse_coo_tensor(
        indices=dst_via_ei, values=torch.ones(dst_via_ei.size(1)), size=(num_dst, num_via)
    ).coalesce()

    # Overlap matrix: (num_src, num_dst)
    # Each entry (i, j) is the number of shared 'via' nodes.
    overlap_matrix = torch.sparse.mm(adj_src_via, adj_dst_via.T).coalesce()

    # Calculate normalization factor for each source node (e.g., number of skills per student)
    src_degrees = adj_src_via.sum(dim=1).to_dense()
    # Avoid division by zero for source nodes with no 'via' connections
    src_degrees[src_degrees == 0] = 1.0

    # --- Top-K selection per source node (memory-efficient approach) ---
    all_proxy_edges = []
    # Convert to CSR for efficient row slicing
    overlap_csr = overlap_matrix.to_sparse_csr()

    for i in range(num_src):
        # Get row for source node i
        start, end = overlap_csr.crow_indices()[i], overlap_csr.crow_indices()[i + 1]
        if start == end:
            continue  # No connections for this source node

        col_indices = overlap_csr.col_indices()[start:end]
        values = overlap_csr.values()[start:end]

        # Normalize scores for this source node
        normalized_scores = values / src_degrees[i]

        # Get top_k destination nodes
        num_to_take = min(top_k, len(normalized_scores))
        if num_to_take == 0:
            continue

        _, top_indices_in_row = torch.topk(normalized_scores, k=num_to_take)
        top_dst_indices = col_indices[top_indices_in_row]

        # Create edges for this source node
        src_indices = torch.full_like(top_dst_indices, fill_value=i)
        edges_for_src = torch.stack([src_indices, top_dst_indices])
        all_proxy_edges.append(edges_for_src)

    if all_proxy_edges:
        proxy_edge_index = torch.cat(all_proxy_edges, dim=1)
    else:
        # Ensure tensor is on the correct device even when empty
        proxy_edge_index = torch.empty((2, 0), dtype=torch.long, device=data.device)

    proxy_triple = (src_type, f"PROXY_{src_rel[1]}_{dst_rel[1]}", dst_type)
    log.info(
        "Found %d proxy edges for %s using top_k selection",
        proxy_edge_index.size(1), proxy_triple
    )
    return {proxy_triple: proxy_edge_index} if proxy_edge_index.size(1) > 0 else {}


# ── edge split helper ─────────────────────────────────────────────────────────

def split_edges(
    data: HeteroData,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[HeteroData, Dict, Dict]:
    """
    Split every edge type into train / val / test sets.
    Returns (train_data, val_pos_edges, test_pos_edges)
    where *_pos_edges is {triple: edge_index}.
    The returned train_data contains only training edges.
    """
    torch.manual_seed(seed)
    random.seed(seed)

    train_data = copy.deepcopy(data)
    val_pos:  Dict = {}
    test_pos: Dict = {}

    for triple, store in data.edge_items():
        src_type, rel, dst_type = triple
        # Skip reverse edges (they'll mirror the forward split)
        if rel.startswith("rev_"):
            continue
        ei = store.edge_index
        n  = ei.size(1)
        if n < 10:
            continue   # too few edges to split meaningfully

        perm = torch.randperm(n)
        n_test = max(1, int(n * test_ratio))
        n_val  = max(1, int(n * val_ratio))

        test_idx  = perm[:n_test]
        val_idx   = perm[n_test : n_test + n_val]
        train_idx = perm[n_test + n_val :]

        train_data[triple].edge_index = ei[:, train_idx]
        val_pos[triple]  = ei[:, val_idx]
        test_pos[triple] = ei[:, test_idx]

        # Also update reverse
        rev_triple = (dst_type, f"rev_{rel}", src_type)
        if rev_triple in data.edge_types:
            train_data[rev_triple].edge_index = ei[:, train_idx].flip(0)

    return train_data, val_pos, test_pos


# ── loss helper ───────────────────────────────────────────────────────────────

# def link_pred_loss(
#     model: HeteroGraphSAGE,
#     z_dict: Dict[str, torch.Tensor],
#     pos_edge_dict: Dict,
#     num_neg_samples: int = 2,
# ) -> torch.Tensor:
#     """BCE loss across all relation types with at least one positive edge."""
#     total_loss = torch.tensor(0.0, requires_grad=True)
#     count = 0

#     for triple, pos_ei in pos_edge_dict.items():
#         src_type, _, dst_type = triple
#         if src_type not in z_dict or dst_type not in z_dict:
#             continue

#         z_src = z_dict[src_type]
#         z_dst = z_dict[dst_type]

#         n_src = z_src.size(0)
#         n_dst = z_dst.size(0)

#         # Positive scores
#         s_idx = pos_ei[0]
#         d_idx = pos_ei[1]
#         if s_idx.max() >= n_src or d_idx.max() >= n_dst:
#             continue

#         pos_score = model.decode(z_src[s_idx], z_dst[d_idx])

#         # Negative samples
#         num_neg = pos_ei.size(1) * num_neg_samples
#         neg_s = torch.randint(0, n_src, (num_neg,), device=pos_ei.device)
#         neg_d = torch.randint(0, n_dst, (num_neg,), device=pos_ei.device)
#         neg_score = model.decode(z_src[neg_s], z_dst[neg_d])

#         labels = torch.cat([
#             torch.ones(pos_score.size(0)),
#             torch.zeros(neg_score.size(0)),
#         ]).to(pos_ei.device)
#         scores = torch.cat([pos_score, neg_score])

#         loss = F.binary_cross_entropy_with_logits(scores, labels)
#         total_loss = total_loss + loss
#         count += 1

#     return total_loss / max(count, 1)
# ------------------------------------
# def link_pred_loss(
#     model,
#     z_dict: Dict[str, torch.Tensor],
#     pos_edge_dict: Dict,
#     num_neg_samples: int = 3,  # Increased from 2 to cast a wider net
#     margin: float = 0.5,       # The "No-Fly Zone" distance!
# ) -> torch.Tensor:
#     """
#     Computes a Margin Ranking Loss using Hard Negative Mining.
#     Forces the model to maintain a strict geometric distance (margin) 
#     between true edges and the hardest false edges.
#     """
#     # Initialize total_loss on the correct device dynamically
#     device = next(iter(pos_edge_dict.values())).device
#     total_loss = torch.tensor(0.0, requires_grad=True, device=device)
#     count = 0

#     for triple, pos_ei in pos_edge_dict.items():
#         src_type, _, dst_type = triple
#         if src_type not in z_dict or dst_type not in z_dict:
#             continue

#         z_src = z_dict[src_type]
#         z_dst = z_dict[dst_type]

#         n_src = z_src.size(0)
#         n_dst = z_dst.size(0)

#         s_idx = pos_ei[0]
#         d_idx = pos_ei[1]
        
#         if s_idx.max() >= n_src or d_idx.max() >= n_dst:
#             continue

#         # ---------------------------------------------------------
#         # 1. Score the Positive Edges
#         # Shape: [Num_Edges]
#         # ---------------------------------------------------------
#         pos_score = model.decode(z_src[s_idx], z_dst[d_idx])
#         num_edges = pos_score.size(0)

#         # ---------------------------------------------------------
#         # 2. Hard Negative Mining
#         # Instead of just taking 1 random negative, we sample K negatives
#         # for EACH positive edge, score all of them, and only punish 
#         # the model for the HARDEST one (the one it scored the highest).
#         # ---------------------------------------------------------
#         # Shape: [Num_Edges, K]
#         neg_d_idx = torch.randint(0, n_dst, (num_edges, num_neg_samples), device=device)
        
#         # We need to reshape our source nodes to match the negative matrix
#         # s_idx_expanded shape: [Num_Edges, K]
#         s_idx_expanded = s_idx.unsqueeze(1).expand(-1, num_neg_samples)
        
#         # Flatten to score them all at once through the decoder
#         neg_score_flat = model.decode(z_src[s_idx_expanded.flatten()], z_dst[neg_d_idx.flatten()])
        
#         # Reshape back to [Num_Edges, K] and find the max score per row
#         neg_score_matrix = neg_score_flat.view(num_edges, num_neg_samples)
        
#         # This is the secret sauce: grabbing the negative the model was most confused by
#         hard_neg_score = neg_score_matrix.max(dim=1).values 

#         # ---------------------------------------------------------
#         # 3. Margin Ranking Loss
#         # Formula: max(0, margin - pos_score + hard_neg_score)
#         # ---------------------------------------------------------
#         # We want pos_score to be strictly greater than hard_neg_score by at least `margin`
#         target = torch.ones_like(pos_score)
#         loss = F.margin_ranking_loss(pos_score, hard_neg_score, target, margin=margin)
        
#         total_loss = total_loss + loss
#         count += 1

#     return total_loss / max(count, 1)

def bpr_loss(
    model,
    z_dict: Dict[str, torch.Tensor],
    proxy_pos_edges: Dict[Tuple[str, str, str], torch.Tensor],
) -> torch.Tensor:
    """
    Computes the Bayesian Personalized Ranking (BPR) loss for proxy edges.
    For each (source, positive_dest) pair, it samples a negative destination
    and pushes the positive pair's score higher than the negative's.
    """
    total_loss = torch.tensor(0.0, device=next(iter(z_dict.values())).device)
    count = 0

    for triple, pos_edge_index in proxy_pos_edges.items():
        src_type, _, dst_type = triple
        if src_type not in z_dict or dst_type not in z_dict:
            continue

        z_src = z_dict[src_type]
        z_dst = z_dict[dst_type]
        num_dst_nodes = z_dst.size(0)

        if num_dst_nodes == 0:
            continue

        src_indices = pos_edge_index[0]
        pos_dst_indices = pos_edge_index[1]

        num_pos_edges = pos_edge_index.size(1)
        neg_dst_indices = torch.randint(
            0, num_dst_nodes, (num_pos_edges,), device=z_dst.device
        )

        pos_scores = model.decode(z_src[src_indices], z_dst[pos_dst_indices])
        neg_scores = model.decode(z_src[src_indices], z_dst[neg_dst_indices])

        loss = F.logsigmoid(pos_scores - neg_scores).neg().mean()

        total_loss += loss
        count += 1

    return total_loss / max(count, 1)


def bpr_loss_hard_negatives(
    model,
    z_dict: Dict[str, torch.Tensor],
    proxy_pos_edges: Dict[Tuple[str, str, str], torch.Tensor],
    num_neg_samples: int = 5,
) -> torch.Tensor:
    """
    Computes the Bayesian Personalized Ranking (BPR) loss with hard negative mining.
    For each positive pair, it samples multiple negative candidates and uses the
    one with the highest score (the "hardest" negative) for the loss calculation.
    """
    total_loss = torch.tensor(0.0, device=next(iter(z_dict.values())).device)
    count = 0

    for triple, pos_edge_index in proxy_pos_edges.items():
        src_type, _, dst_type = triple
        if src_type not in z_dict or dst_type not in z_dict:
            continue

        z_src = z_dict[src_type]
        z_dst = z_dict[dst_type]
        num_dst_nodes = z_dst.size(0)

        if num_dst_nodes == 0:
            continue

        src_indices = pos_edge_index[0]
        pos_dst_indices = pos_edge_index[1]
        num_pos_edges = pos_edge_index.size(1)

        # 1. Score the positive edges
        pos_scores = model.decode(z_src[src_indices], z_dst[pos_dst_indices])

        # 2. Hard Negative Mining
        # For each positive edge, sample K negative destination candidates
        neg_dst_candidates = torch.randint(
            0, num_dst_nodes, (num_pos_edges, num_neg_samples), device=z_dst.device
        )
        src_indices_expanded = src_indices.unsqueeze(1).expand(-1, num_neg_samples)

        # Get embeddings for all candidates and score them
        z_src_expanded = z_src[src_indices_expanded.flatten()]
        z_dst_candidates_emb = z_dst[neg_dst_candidates.flatten()]
        candidate_scores_flat = model.decode(z_src_expanded, z_dst_candidates_emb)
        candidate_scores_matrix = candidate_scores_flat.view(num_pos_edges, num_neg_samples)

        # Find the score of the hardest negative for each positive edge
        hard_neg_scores, _ = candidate_scores_matrix.max(dim=1)

        # 3. Calculate BPR loss using the hard negatives
        loss = F.logsigmoid(pos_scores - hard_neg_scores).neg().mean()

        total_loss += loss
        count += 1

    return total_loss / max(count, 1)


# ── AUC helper ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_auc(
    model: HeteroGraphSAGE,
    data: HeteroData,
    pos_edge_dict: Dict,
    device: torch.device,
) -> float:
    from sklearn.metrics import roc_auc_score
    import numpy as np

    model.eval()
    z_dict = model(data.x_dict, data.edge_index_dict)

    all_labels, all_scores = [], []

    for triple, pos_ei in pos_edge_dict.items():
        src_type, _, dst_type = triple
        if src_type not in z_dict or dst_type not in z_dict:
            continue

        z_src = z_dict[src_type]
        z_dst = z_dict[dst_type]
        n_src, n_dst = z_src.size(0), z_dst.size(0)

        s_idx = pos_ei[0].to(device)
        d_idx = pos_ei[1].to(device)
        if s_idx.max() >= n_src or d_idx.max() >= n_dst:
            continue

        pos_scores = model.decode(z_src[s_idx], z_dst[d_idx]).cpu().numpy()

        num_neg = len(s_idx)
        neg_s = torch.randint(0, n_src, (num_neg,))
        neg_d = torch.randint(0, n_dst, (num_neg,))
        neg_scores = model.decode(z_src[neg_s], z_dst[neg_d]).cpu().numpy()

        all_labels.extend([1] * len(pos_scores) + [0] * len(neg_scores))
        all_scores.extend(pos_scores.tolist() + neg_scores.tolist())

    if len(set(all_labels)) < 2:
        return 0.5
    return float(roc_auc_score(all_labels, all_scores))


# ── trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(
        self,
        model:     HeteroGraphSAGE,
        cfg:       TrainingConfig,
        gnn_cfg:   GraphSAGEConfig,
    ):
        self.model   = model
        self.cfg     = cfg
        self.device  = torch.device(cfg.device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5
        )

        # History for plotting
        self.train_losses: List[float] = []
        self.val_aucs:     List[float] = []
        self.val_losses:   List[float] = []

    def train(
        self,
        data:  HeteroData,
    ) -> Dict[str, Any]:
        """Full training loop. Returns result dict."""
        os.makedirs("outputs", exist_ok=True)
        best_val_auc   = 0.0
        patience_count = 0
        best_state     = None

        # Move all data to device
        data = data.to(self.device)

        # Create proxy edges for BPR loss based on skill overlap
        proxy_pos_edges = create_proxy_edges(
            data=data,
            src_type="Student",
            via_type="Skill",
            dst_type="Job",
            src_rel=("Student", "KNOWS", "Skill"),
            dst_rel=("Job", "REQUIRES", "Skill"),
            # threshold=3,  # Students and Jobs must share at least 3 skills
            top_k=10 # For each student, find top 10 jobs by normalized skill overlap
        
        )
        proxy_pos_edges = {k: v.to(self.device) for k, v in proxy_pos_edges.items()}

        # Split proxy edges for aligned validation
        proxy_train_edges = {}
        proxy_val_edges = {}
        proxy_test_edges = {}
        if proxy_pos_edges:
            # We only expect one type of proxy edge, but this handles multiple
            for triple, edge_index in proxy_pos_edges.items():
                n = edge_index.size(1)
                if n == 0: continue
                perm = torch.randperm(n, device=edge_index.device)
                
                n_test = int(self.cfg.test_ratio * n)
                n_val = int(self.cfg.val_ratio * n)

                test_idx = perm[:n_test]
                val_idx = perm[n_test : n_test + n_val]
                train_idx = perm[n_test + n_val :]

                proxy_train_edges[triple] = edge_index[:, train_idx]
                proxy_val_edges[triple] = edge_index[:, val_idx]
                proxy_test_edges[triple] = edge_index[:, test_idx]
                log.info(
                    "Split proxy edges for %s: %d train, %d val, %d test",
                    triple, train_idx.size(0), val_idx.size(0), test_idx.size(0)
                )

        if not proxy_train_edges:
            log.error("No proxy edges to train on after splitting. BPR training cannot proceed. Check data and threshold.")

        log.info("Starting training for %d epochs", self.cfg.epochs)

        for epoch in range(1, self.cfg.epochs + 1):
            # ── train step ──
            self.model.train()
            self.optimizer.zero_grad()
            z_dict = self.model(data.x_dict, data.edge_index_dict)

            # The training objective is now BPR loss on the *training split* of proxy edges
            if proxy_train_edges:
                loss = bpr_loss_hard_negatives(
                    self.model, z_dict, proxy_train_edges, self.cfg.num_hard_neg_samples
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            else:
                loss = torch.tensor(0.0)

            # ── val step ──
            # The validation metric is now AUC on the held-out PROXY edges
            val_auc  = evaluate_auc(self.model, data, proxy_val_edges, self.device)
            val_loss = self._val_loss(data, proxy_val_edges)

            self.train_losses.append(float(loss.detach()))
            self.val_aucs.append(val_auc)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == 1:
                log.info(
                    "Epoch %3d | loss %.4f | val_loss %.4f | val_AUC %.4f",
                    epoch, loss.item(), val_loss, val_auc,
                )

            # ── early stopping ──
            if val_auc > best_val_auc + 1e-4:
                best_val_auc   = val_auc
                patience_count = 0
                best_state     = copy.deepcopy(self.model.state_dict())
                torch.save(best_state, CHECKPOINT_PATH)
            else:
                patience_count += 1
                if patience_count >= self.cfg.patience:
                    log.info("Early stopping at epoch %d", epoch)
                    break

        # ── final eval on best model ──
        if best_state is not None:
            self.model.load_state_dict(best_state)
        # Final evaluation is on the held-out PROXY edges
        test_auc = evaluate_auc(self.model, data, proxy_test_edges, self.device)
        log.info("Final Test AUC on PROXY edges: %.4f", test_auc)

        return {
            "train_losses": self.train_losses,
            "val_aucs":     self.val_aucs,
            "val_losses":   self.val_losses,
            "best_val_auc": best_val_auc,
            "test_auc":     test_auc,
            "epochs_run":   len(self.train_losses),
        }

    @torch.no_grad()
    def _val_loss(self, data: HeteroData, val_pos: Dict) -> float:
        # self.model.eval()
        # z = self.model(data.x_dict, data.edge_index_dict)
        # # Since the training loss is BPR, we use a standard BCE loss for
        # # validation on the held-out *real* edges for consistency with AUC.
        # total_loss = 0.0
        # count = 0
        # for triple, pos_ei in val_pos.items():
        #     src_type, _, dst_type = triple
        #     if src_type not in z or dst_type not in z:
        #         continue

        #     z_src, z_dst = z[src_type], z[dst_type]
        #     n_src, n_dst = z_src.size(0), z_dst.size(0)
        #     s_idx, d_idx = pos_ei[0], pos_ei[1]
        #     if s_idx.max() >= n_src or d_idx.max() >= n_dst:
        #         continue

        #     pos_score = self.model.decode(z_src[s_idx], z_dst[d_idx])
        #     neg_s = torch.randint(0, n_src, (len(s_idx),), device=pos_ei.device)
        #     neg_d = torch.randint(0, n_dst, (len(s_idx),), device=pos_ei.device)
        #     neg_score = self.model.decode(z_src[neg_s], z_dst[neg_d])

        #     scores = torch.cat([pos_score, neg_score])
        #     labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        #     loss = F.binary_cross_entropy_with_logits(scores, labels)
        #     total_loss += loss.item()
        #     count += 1
        # return total_loss / max(count, 1)
        self.model.eval()
        z = self.model(data.x_dict, data.edge_index_dict)
        
        # Use the hard negative BPR loss for validation for consistency
        val_loss_tensor = bpr_loss_hard_negatives(
            self.model, z, val_pos, self.cfg.num_hard_neg_samples
        )
        
        return val_loss_tensor.item()

    @torch.no_grad()
    def get_embeddings(
        self,
        data: HeteroData,
    ) -> Dict[str, torch.Tensor]:
        self.model.eval()
        data = data.to(self.device)
        return {k: v.cpu() for k, v in self.model(data.x_dict, data.edge_index_dict).items()}