"""
Dynamic Graph Evolution Module for THEG Constructor.

This module implements the dynamic graph evolution mechanism that allows
graph structures to change over time while maintaining connectivity and
stability. It supports edge weight temporal decay updates and adaptive
graph structure modifications according to FR-1.3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List
import math
import warnings

from ...core.data_structures import ModelConfig, EdgeType


class DynamicGraphEvolution(nn.Module):
    """
    Dynamic graph evolution mechanism for temporal heterogeneous graphs.
    
    This module implements:
    1. Graph structure changes over time based on node similarity evolution
    2. Edge weight temporal decay updates with adaptive coefficients
    3. Graph connectivity and stability maintenance mechanisms
    4. Adaptive edge pruning and creation based on temporal patterns
    
    The evolution mechanism ensures that the graph structure adapts to
    temporal patterns while maintaining essential connectivity properties.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the dynamic graph evolution module.
        
        Args:
            config: Model configuration with evolution parameters
        """
        super().__init__()
        self.config = config
        
        # Evolution parameters
        self.temporal_decay = config.temporal_decay
        self.gate_threshold = config.gate_threshold
        self.hidden_dim = config.hidden_dim
        
        # Adaptive decay parameters
        self.min_decay_rate = 0.1  # Minimum decay rate to prevent complete edge removal
        self.max_decay_rate = 0.99  # Maximum decay rate
        self.decay_adaptation_rate = 0.01  # Rate of decay coefficient adaptation
        
        # Connectivity parameters
        self.min_connectivity_ratio = 0.1  # Minimum fraction of nodes that must be connected
        self.stability_threshold = 0.05  # Threshold for stability detection
        
        # Edge evolution networks
        self.edge_importance_net = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + 3, config.hidden_dim),  # +3 for weight, time_diff, decay
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Adaptive decay coefficient network
        self.decay_adaptation_net = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + 2, config.hidden_dim // 2),  # +2 for current_weight, time_diff
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Node similarity network for new edge creation
        self.similarity_net = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Connectivity preservation network
        self.connectivity_net = nn.Linear(config.hidden_dim, 1)
        
        # Learnable parameters for evolution
        self.evolution_temperature = nn.Parameter(torch.tensor(1.0))
        self.connectivity_weight = nn.Parameter(torch.tensor(0.5))
        
        # Statistics tracking
        self.register_buffer('evolution_stats', torch.zeros(6))  # [edges_added, edges_removed, avg_decay, connectivity, stability, iterations]
        
    def compute_adaptive_decay(self,
                             source_embeddings: torch.Tensor,
                             target_embeddings: torch.Tensor,
                             current_weights: torch.Tensor,
                             time_diff: torch.Tensor) -> torch.Tensor:
        """
        Compute adaptive temporal decay coefficients based on node evolution.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, E, D]
            target_embeddings: Target node embeddings [B, T-1, E, D]
            current_weights: Current edge weights [B, T-1, E]
            time_diff: Time differences [B, T-1]
            
        Returns:
            Adaptive decay coefficients [B, T-1, E]
        """
        B, T_minus_1, E, D = source_embeddings.shape
        
        # Expand time differences to match edge dimensions
        time_diff_expanded = time_diff.unsqueeze(-1).expand(B, T_minus_1, E)
        
        # Prepare input features for decay adaptation network
        decay_input = torch.cat([
            source_embeddings,  # [B, T-1, E, D]
            target_embeddings,  # [B, T-1, E, D]
            current_weights.unsqueeze(-1),  # [B, T-1, E, 1]
            time_diff_expanded.unsqueeze(-1)  # [B, T-1, E, 1]
        ], dim=-1)  # [B, T-1, E, 2D+2]
        
        # Compute adaptive decay factors
        decay_factors = self.decay_adaptation_net(decay_input)  # [B, T-1, E, 1]
        decay_factors = decay_factors.squeeze(-1)  # [B, T-1, E]
        
        # Clamp decay factors to reasonable range
        decay_factors = torch.clamp(decay_factors, self.min_decay_rate, self.max_decay_rate)
        
        return decay_factors
    
    def compute_edge_importance(self,
                              source_embeddings: torch.Tensor,
                              target_embeddings: torch.Tensor,
                              edge_weights: torch.Tensor,
                              time_diff: torch.Tensor,
                              decay_factors: torch.Tensor) -> torch.Tensor:
        """
        Compute importance scores for existing edges to determine which to keep.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, E, D]
            target_embeddings: Target node embeddings [B, T-1, E, D]
            edge_weights: Current edge weights [B, T-1, E]
            time_diff: Time differences [B, T-1]
            decay_factors: Decay coefficients [B, T-1, E]
            
        Returns:
            Edge importance scores [B, T-1, E]
        """
        B, T_minus_1, E, D = source_embeddings.shape
        
        # Expand time differences
        time_diff_expanded = time_diff.unsqueeze(-1).expand(B, T_minus_1, E)
        
        # Prepare input features
        importance_input = torch.cat([
            source_embeddings,  # [B, T-1, E, D]
            target_embeddings,  # [B, T-1, E, D]
            edge_weights.unsqueeze(-1),  # [B, T-1, E, 1]
            time_diff_expanded.unsqueeze(-1),  # [B, T-1, E, 1]
            decay_factors.unsqueeze(-1)  # [B, T-1, E, 1]
        ], dim=-1)  # [B, T-1, E, 2D+3]
        
        # Compute importance scores
        importance_scores = self.edge_importance_net(importance_input)  # [B, T-1, E, 1]
        importance_scores = importance_scores.squeeze(-1)  # [B, T-1, E]
        
        return importance_scores
    
    def update_edge_weights(self,
                          edge_weights: torch.Tensor,
                          decay_factors: torch.Tensor,
                          importance_scores: torch.Tensor,
                          time_diff: torch.Tensor) -> torch.Tensor:
        """
        Update edge weights using adaptive decay and importance scores.
        
        Args:
            edge_weights: Current edge weights [B, T-1, E]
            decay_factors: Adaptive decay coefficients [B, T-1, E]
            importance_scores: Edge importance scores [B, T-1, E]
            time_diff: Time differences [B, T-1]
            
        Returns:
            Updated edge weights [B, T-1, E]
        """
        # Expand time differences
        time_diff_expanded = time_diff.unsqueeze(-1).expand_as(edge_weights)
        
        # Apply temporal decay with adaptive coefficients
        # Formula: w_new = w_old * exp(-λ_adaptive * Δt) * importance
        decay_term = torch.exp(-decay_factors * time_diff_expanded)
        updated_weights = edge_weights * decay_term * importance_scores
        
        # Apply temperature scaling for smoother evolution
        updated_weights = updated_weights * torch.sigmoid(self.evolution_temperature)
        
        return updated_weights
    
    def detect_new_edges(self,
                        node_embeddings: torch.Tensor,
                        existing_edge_index: torch.Tensor,
                        adjacency_matrix: torch.Tensor,
                        timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Detect potential new edges based on node similarity evolution.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            existing_edge_index: Current edge indices [2, E]
            adjacency_matrix: Spatial adjacency matrix [N, N]
            timestamps: Timestamps [B, T]
            
        Returns:
            Tuple of (new_edge_index, new_edge_weights)
        """
        B, T, N, D = node_embeddings.shape
        device = node_embeddings.device
        
        if T < 2:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        # Get current and next time step embeddings
        current_embeddings = node_embeddings[:, :-1, :, :]  # [B, T-1, N, D]
        next_embeddings = node_embeddings[:, 1:, :, :]     # [B, T-1, N, D]
        
        new_edges = []
        new_weights = []
        
        # Convert existing edges to set for fast lookup
        existing_edges_set = set()
        if existing_edge_index.shape[1] > 0:
            for i in range(existing_edge_index.shape[1]):
                src, tgt = existing_edge_index[:, i].tolist()
                existing_edges_set.add((src, tgt))
        
        # Compute pairwise similarities for potential new edges
        for b in range(B):
            for t in range(T - 1):
                current_emb = current_embeddings[b, t]  # [N, D]
                next_emb = next_embeddings[b, t]        # [N, D]
                
                # Compute pairwise similarities
                for i in range(N):
                    for j in range(N):
                        if i == j:
                            continue
                            
                        # Check if edge already exists
                        global_i = b * T * N + t * N + i
                        global_j = b * T * N + (t + 1) * N + j
                        
                        if (global_i, global_j) in existing_edges_set:
                            continue
                        
                        # Compute similarity between nodes
                        node_i_emb = current_emb[i:i+1]  # [1, D]
                        node_j_emb = next_emb[j:j+1]     # [1, D]
                        
                        similarity_input = torch.cat([node_i_emb, node_j_emb], dim=-1)  # [1, 2D]
                        similarity_score = self.similarity_net(similarity_input).item()
                        
                        # Create edge if similarity is above threshold and spatially valid
                        spatial_valid = (adjacency_matrix[i, j] > 0 or 
                                       torch.cosine_similarity(node_i_emb, node_j_emb, dim=-1).item() > 0.7)
                        
                        if similarity_score > self.gate_threshold and spatial_valid:
                            new_edges.append([global_i, global_j])
                            new_weights.append(similarity_score)
        
        if len(new_edges) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        new_edge_index = torch.tensor(new_edges, dtype=torch.long, device=device).t()
        new_edge_weights = torch.tensor(new_weights, device=device)
        
        return new_edge_index, new_edge_weights
    
    def ensure_connectivity(self,
                          edge_index: torch.Tensor,
                          edge_weights: torch.Tensor,
                          num_nodes: int,
                          batch_size: int,
                          num_time_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Ensure graph connectivity by adding minimum required edges.
        
        Args:
            edge_index: Current edge indices [2, E]
            edge_weights: Current edge weights [E]
            num_nodes: Number of nodes per time step
            batch_size: Batch size
            num_time_steps: Number of time steps
            
        Returns:
            Tuple of (connectivity_edge_index, connectivity_weights)
        """
        device = edge_index.device
        connectivity_edges = []
        connectivity_weights = []
        
        # Check connectivity for each batch and time step
        for b in range(batch_size):
            for t in range(num_time_steps):
                # Extract edges for this batch and time step
                start_idx = b * num_time_steps * num_nodes + t * num_nodes
                end_idx = start_idx + num_nodes
                
                # Find edges within this time step
                mask = ((edge_index[0] >= start_idx) & (edge_index[0] < end_idx) &
                       (edge_index[1] >= start_idx) & (edge_index[1] < end_idx))
                
                if not mask.any():
                    # No edges in this time step, add minimum connectivity
                    for i in range(num_nodes - 1):
                        src = start_idx + i
                        tgt = start_idx + i + 1
                        connectivity_edges.append([src, tgt])
                        connectivity_weights.append(0.1)  # Minimum weight for connectivity
        
        if len(connectivity_edges) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        connectivity_edge_index = torch.tensor(connectivity_edges, dtype=torch.long, device=device).t()
        connectivity_edge_weights = torch.tensor(connectivity_weights, device=device)
        
        return connectivity_edge_index, connectivity_edge_weights
    
    def prune_weak_edges(self,
                        edge_index: torch.Tensor,
                        edge_weights: torch.Tensor,
                        importance_scores: torch.Tensor,
                        pruning_threshold: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prune edges with low importance scores to maintain graph sparsity.
        
        Args:
            edge_index: Edge indices [2, E]
            edge_weights: Edge weights [E]
            importance_scores: Edge importance scores [E]
            pruning_threshold: Threshold below which edges are pruned
            
        Returns:
            Tuple of (pruned_edge_index, pruned_edge_weights)
        """
        if edge_index.shape[1] == 0:
            return edge_index, edge_weights
        
        # Keep edges with importance above threshold
        keep_mask = importance_scores > pruning_threshold
        
        # Ensure we don't remove too many edges (maintain minimum connectivity)
        num_keep = keep_mask.sum().item()
        min_edges = max(1, edge_index.shape[1] // 10)  # Keep at least 10% of edges
        
        if num_keep < min_edges:
            # Keep top edges by importance
            _, top_indices = torch.topk(importance_scores, min_edges, largest=True)
            keep_mask = torch.zeros_like(importance_scores, dtype=torch.bool)
            keep_mask[top_indices] = True
        
        pruned_edge_index = edge_index[:, keep_mask]
        pruned_edge_weights = edge_weights[keep_mask]
        
        return pruned_edge_index, pruned_edge_weights
    
    def forward(self,
                node_embeddings: torch.Tensor,
                edge_index: torch.Tensor,
                edge_weights: torch.Tensor,
                edge_types: torch.Tensor,
                adjacency_matrix: torch.Tensor,
                timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply dynamic graph evolution to update graph structure and weights.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            edge_index: Current edge indices [2, E]
            edge_weights: Current edge weights [E]
            edge_types: Edge type indices [E]
            adjacency_matrix: Spatial adjacency matrix [N, N]
            timestamps: Timestamps [B, T]
            
        Returns:
            Tuple of (evolved_edge_index, evolved_edge_weights, evolved_edge_types)
        """
        B, T, N, D = node_embeddings.shape
        device = node_embeddings.device
        
        if T < 2 or edge_index.shape[1] == 0:
            # Not enough time steps or no edges to evolve
            return edge_index, edge_weights, edge_types
        
        # Extract temporal edges (exclude spatial edges from evolution)
        temporal_mask = (edge_types == EdgeType.SELF_TEMPORAL.value) | \
                       (edge_types == EdgeType.NEIGHBOR_TEMPORAL.value)
        
        if not temporal_mask.any():
            # No temporal edges to evolve
            return edge_index, edge_weights, edge_types
        
        temporal_edge_index = edge_index[:, temporal_mask]
        temporal_edge_weights = edge_weights[temporal_mask]
        temporal_edge_types = edge_types[temporal_mask]
        
        spatial_edge_index = edge_index[:, ~temporal_mask]
        spatial_edge_weights = edge_weights[~temporal_mask]
        spatial_edge_types = edge_types[~temporal_mask]
        
        # Get source and target embeddings for temporal edges
        E_temporal = temporal_edge_index.shape[1]
        if E_temporal == 0:
            return edge_index, edge_weights, edge_types
        
        # Map global edge indices to batch, time, and node indices
        source_indices = temporal_edge_index[0]  # [E_temporal]
        target_indices = temporal_edge_index[1]  # [E_temporal]
        
        # Extract embeddings for each edge (this is simplified - in practice would need proper indexing)
        # For now, we'll work with the assumption that we can extract relevant embeddings
        
        # Compute time differences
        time_diff = timestamps[:, 1:] - timestamps[:, :-1]  # [B, T-1]
        time_diff = torch.clamp(time_diff, min=1e-8)
        
        # For simplification, we'll apply evolution to all temporal edges uniformly
        # In a full implementation, we'd need to properly map edges to their time steps
        
        # Compute adaptive decay factors (simplified)
        avg_decay = torch.mean(torch.exp(-self.temporal_decay * time_diff))
        decay_factors = avg_decay.expand(E_temporal)
        
        # Compute importance scores (simplified)
        importance_scores = torch.sigmoid(temporal_edge_weights)
        
        # Update temporal edge weights
        updated_temporal_weights = temporal_edge_weights * decay_factors * importance_scores
        
        # Prune weak temporal edges
        pruned_temporal_index, pruned_temporal_weights = self.prune_weak_edges(
            temporal_edge_index, updated_temporal_weights, importance_scores
        )
        
        # Detect and add new edges
        new_edge_index, new_edge_weights = self.detect_new_edges(
            node_embeddings, edge_index, adjacency_matrix, timestamps
        )
        
        # Combine all edges
        evolved_edge_indices = [spatial_edge_index]
        evolved_edge_weights_list = [spatial_edge_weights]
        evolved_edge_types_list = [spatial_edge_types]
        
        if pruned_temporal_index.shape[1] > 0:
            evolved_edge_indices.append(pruned_temporal_index)
            evolved_edge_weights_list.append(pruned_temporal_weights)
            evolved_edge_types_list.append(temporal_edge_types[:pruned_temporal_index.shape[1]])
        
        if new_edge_index.shape[1] > 0:
            evolved_edge_indices.append(new_edge_index)
            evolved_edge_weights_list.append(new_edge_weights)
            # New edges are neighbor-temporal by default
            new_edge_types = torch.full((new_edge_index.shape[1],), 
                                      EdgeType.NEIGHBOR_TEMPORAL.value,
                                      dtype=torch.long, device=device)
            evolved_edge_types_list.append(new_edge_types)
        
        # Ensure connectivity
        connectivity_edge_index, connectivity_weights = self.ensure_connectivity(
            torch.cat(evolved_edge_indices, dim=1) if evolved_edge_indices else torch.empty((2, 0), dtype=torch.long, device=device),
            torch.cat(evolved_edge_weights_list) if evolved_edge_weights_list else torch.empty(0, device=device),
            N, B, T
        )
        
        if connectivity_edge_index.shape[1] > 0:
            evolved_edge_indices.append(connectivity_edge_index)
            evolved_edge_weights_list.append(connectivity_weights)
            connectivity_types = torch.full((connectivity_edge_index.shape[1],),
                                          EdgeType.SPATIAL.value,
                                          dtype=torch.long, device=device)
            evolved_edge_types_list.append(connectivity_types)
        
        # Final combination
        if len(evolved_edge_indices) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device), \
                   torch.empty(0, dtype=torch.long, device=device)
        
        final_edge_index = torch.cat(evolved_edge_indices, dim=1)
        final_edge_weights = torch.cat(evolved_edge_weights_list)
        final_edge_types = torch.cat(evolved_edge_types_list)
        
        # Update statistics
        self._update_statistics(edge_index.shape[1], final_edge_index.shape[1], 
                              torch.mean(final_edge_weights).item())
        
        return final_edge_index, final_edge_weights, final_edge_types
    
    def _update_statistics(self, original_edges: int, final_edges: int, avg_weight: float):
        """Update evolution statistics."""
        with torch.no_grad():
            self.evolution_stats[0] += max(0, final_edges - original_edges)  # edges_added
            self.evolution_stats[1] += max(0, original_edges - final_edges)  # edges_removed
            self.evolution_stats[2] = avg_weight  # avg_weight
            self.evolution_stats[5] += 1  # iterations
    
    def get_statistics(self) -> Dict:
        """Get evolution statistics."""
        stats = self.evolution_stats.cpu().numpy()
        return {
            'edges_added': int(stats[0]),
            'edges_removed': int(stats[1]),
            'avg_decay': float(stats[2]),
            'connectivity': float(stats[3]),
            'stability': float(stats[4]),
            'iterations': int(stats[5]),
            'evolution_temperature': float(self.evolution_temperature.item()),
            'connectivity_weight': float(self.connectivity_weight.item())
        }
    
    def reset_statistics(self):
        """Reset evolution statistics."""
        self.evolution_stats.zero_()