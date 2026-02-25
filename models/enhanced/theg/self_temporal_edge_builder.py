"""
Self-Temporal Edge Builder for THEG Constructor.

This module implements the self-temporal edge construction according to 
formulas 2-3 from the THeGraL-AD paper. Self-temporal edges connect the 
same node across adjacent time steps with proper temporal decay and gating.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math

from ...core.data_structures import ModelConfig, EdgeType


class SelfTemporalEdgeBuilder(nn.Module):
    """
    Builds self-temporal edges according to paper formulas 2-3.
    
    Self-temporal edges connect each node to itself in adjacent time steps,
    implementing temporal decay coefficient λ and gating factor g as specified
    in the paper.
    
    Formula 2: Self-temporal edge weight computation
    Formula 3: Temporal decay and gating mechanism
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the self-temporal edge builder.
        
        Args:
            config: Model configuration containing temporal parameters
        """
        super().__init__()
        self.config = config
        
        # Temporal decay coefficient λ (lambda) from paper
        self.temporal_decay = config.temporal_decay
        
        # Gating threshold for edge creation
        self.gate_threshold = config.gate_threshold
        
        # Maximum temporal distance for edge creation
        self.max_temporal_distance = config.max_temporal_distance
        
        # Learnable gating function parameters
        # Formula 3: g(h_i^t, h_i^{t+1}) - gating function
        self.gate_projection = nn.Linear(config.hidden_dim * 2, 1)
        self.gate_activation = nn.Sigmoid()
        
        # Temporal weight computation network
        # Formula 2: w_{ii}^{t,t+1} computation
        self.temporal_weight_net = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + 1, config.hidden_dim),  # +1 for time difference
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def compute_temporal_decay(self, time_diff: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal decay factor according to paper formula.
        
        Args:
            time_diff: Time difference between adjacent steps [B, T-1]
            
        Returns:
            Decay factors [B, T-1]
        """
        # Formula: exp(-λ * Δt) where λ is temporal_decay and Δt is time_diff
        return torch.exp(-self.temporal_decay * time_diff)
    
    def compute_gating_factor(self, 
                            source_embeddings: torch.Tensor,
                            target_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute gating factor g according to formula 3.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, N, D]
            target_embeddings: Target node embeddings [B, T-1, N, D]
            
        Returns:
            Gating factors [B, T-1, N]
        """
        # Concatenate source and target embeddings
        combined = torch.cat([source_embeddings, target_embeddings], dim=-1)  # [B, T-1, N, 2D]
        
        # Apply gating network
        gate_logits = self.gate_projection(combined)  # [B, T-1, N, 1]
        gate_factors = self.gate_activation(gate_logits.squeeze(-1))  # [B, T-1, N]
        
        return gate_factors
    
    def compute_temporal_weights(self,
                               source_embeddings: torch.Tensor,
                               target_embeddings: torch.Tensor,
                               time_diff: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal edge weights according to formula 2.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, N, D]
            target_embeddings: Target node embeddings [B, T-1, N, D]
            time_diff: Time differences [B, T-1]
            
        Returns:
            Temporal weights [B, T-1, N]
        """
        B, T_minus_1, N, D = source_embeddings.shape
        
        # Expand time_diff to match node dimensions
        time_diff_expanded = time_diff.unsqueeze(-1).expand(B, T_minus_1, N)  # [B, T-1, N]
        
        # Concatenate embeddings and time difference
        combined_features = torch.cat([
            source_embeddings,  # [B, T-1, N, D]
            target_embeddings,  # [B, T-1, N, D]
            time_diff_expanded.unsqueeze(-1)  # [B, T-1, N, 1]
        ], dim=-1)  # [B, T-1, N, 2D+1]
        
        # Compute temporal weights using the network
        temporal_weights = self.temporal_weight_net(combined_features)  # [B, T-1, N, 1]
        temporal_weights = temporal_weights.squeeze(-1)  # [B, T-1, N]
        
        return temporal_weights
    
    def build_edge_indices(self, 
                          batch_size: int,
                          num_time_steps: int, 
                          num_nodes: int,
                          valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Build edge indices for self-temporal edges.
        
        Args:
            batch_size: Batch size
            num_time_steps: Number of time steps
            num_nodes: Number of nodes
            valid_mask: Mask indicating valid edges [B, T-1, N]
            
        Returns:
            Edge indices [2, E] where E is number of valid edges
        """
        device = valid_mask.device
        
        # Create base indices for all possible self-temporal edges
        # Each node connects to itself in the next time step
        edge_list = []
        
        for b in range(batch_size):
            for t in range(num_time_steps - 1):
                for n in range(num_nodes):
                    if valid_mask[b, t, n]:
                        # Source: node n at time t in batch b
                        # Target: node n at time t+1 in batch b
                        source_idx = b * num_time_steps * num_nodes + t * num_nodes + n
                        target_idx = b * num_time_steps * num_nodes + (t + 1) * num_nodes + n
                        
                        edge_list.append([source_idx, target_idx])
        
        if len(edge_list) == 0:
            # Return empty edge index if no valid edges
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        edge_index = torch.tensor(edge_list, dtype=torch.long, device=device).t()
        return edge_index
    
    def forward(self,
                node_embeddings: torch.Tensor,
                timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build self-temporal edges according to formulas 2-3.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            timestamps: Timestamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_weights)
            - edge_index: Edge connectivity [2, E]
            - edge_weights: Edge weights [E]
        """
        B, T, N, D = node_embeddings.shape
        device = node_embeddings.device
        
        if T < 2:
            # Need at least 2 time steps for temporal edges
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        # Extract source and target embeddings for adjacent time steps
        source_embeddings = node_embeddings[:, :-1, :, :]  # [B, T-1, N, D]
        target_embeddings = node_embeddings[:, 1:, :, :]   # [B, T-1, N, D]
        
        # Compute time differences between adjacent steps
        time_diff = timestamps[:, 1:] - timestamps[:, :-1]  # [B, T-1]
        
        # Ensure time differences are positive
        time_diff = torch.clamp(time_diff, min=1e-8)
        
        # Compute temporal decay factors
        decay_factors = self.compute_temporal_decay(time_diff)  # [B, T-1]
        
        # Compute gating factors
        gate_factors = self.compute_gating_factor(source_embeddings, target_embeddings)  # [B, T-1, N]
        
        # Compute temporal weights
        temporal_weights = self.compute_temporal_weights(
            source_embeddings, target_embeddings, time_diff
        )  # [B, T-1, N]
        
        # Expand decay factors to match node dimensions
        decay_factors_expanded = decay_factors.unsqueeze(-1).expand(B, T - 1, N)  # [B, T-1, N]
        
        # Combine all factors according to formulas 2-3
        # Final weight = temporal_weight * decay_factor * gate_factor
        final_weights = temporal_weights * decay_factors_expanded * gate_factors
        
        # Apply gating threshold to determine valid edges
        valid_mask = gate_factors > self.gate_threshold  # [B, T-1, N]
        
        # Build edge indices for valid edges
        edge_index = self.build_edge_indices(B, T, N, valid_mask)
        
        # Extract weights for valid edges only
        if edge_index.shape[1] > 0:
            # Flatten the final_weights and extract valid ones
            final_weights_flat = final_weights.view(-1)  # [B*(T-1)*N]
            valid_mask_flat = valid_mask.view(-1)  # [B*(T-1)*N]
            edge_weights = final_weights_flat[valid_mask_flat]
        else:
            edge_weights = torch.empty(0, device=device)
        
        return edge_index, edge_weights
    
    def get_edge_type(self) -> EdgeType:
        """Get the edge type for self-temporal edges."""
        return EdgeType.SELF_TEMPORAL
    
    def validate_inputs(self, 
                       node_embeddings: torch.Tensor,
                       timestamps: torch.Tensor) -> None:
        """
        Validate input tensors for self-temporal edge construction.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            timestamps: Timestamps [B, T]
            
        Raises:
            ValueError: If inputs are invalid
        """
        if len(node_embeddings.shape) != 4:
            raise ValueError(f"node_embeddings must be 4D [B,T,N,D], got {node_embeddings.shape}")
        
        if len(timestamps.shape) != 2:
            raise ValueError(f"timestamps must be 2D [B,T], got {timestamps.shape}")
        
        B, T, N, D = node_embeddings.shape
        B_t, T_t = timestamps.shape
        
        if B != B_t or T != T_t:
            raise ValueError(f"Batch/time dimensions mismatch: embeddings {(B,T)} vs timestamps {(B_t,T_t)}")
        
        if D != self.config.hidden_dim:
            raise ValueError(f"Hidden dimension mismatch: expected {self.config.hidden_dim}, got {D}")
        
        # Check for NaN or Inf values
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            raise ValueError("node_embeddings contains NaN or Inf values")
        
        if torch.isnan(timestamps).any() or torch.isinf(timestamps).any():
            raise ValueError("timestamps contains NaN or Inf values")
        
        # Check timestamp ordering (should be non-decreasing)
        for b in range(B):
            if not torch.all(timestamps[b, 1:] >= timestamps[b, :-1]):
                raise ValueError(f"Timestamps not non-decreasing in batch {b}")
    
    def get_statistics(self) -> dict:
        """
        Get statistics about the edge builder configuration.
        
        Returns:
            Dictionary with configuration statistics
        """
        return {
            'temporal_decay': self.temporal_decay,
            'gate_threshold': self.gate_threshold,
            'max_temporal_distance': self.max_temporal_distance,
            'hidden_dim': self.config.hidden_dim,
            'edge_type': self.get_edge_type().value
        }