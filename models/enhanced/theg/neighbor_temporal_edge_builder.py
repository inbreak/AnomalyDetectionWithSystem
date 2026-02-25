"""
Neighbor-Temporal Edge Builder for THEG Constructor.

This module implements the neighbor-temporal edge construction according to 
formulas 4-6 from the THeGraL-AD paper. Neighbor-temporal edges connect 
spatially related nodes across adjacent time steps with proper spatial-temporal weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math

from ...core.data_structures import ModelConfig, EdgeType


class NeighborTemporalEdgeBuilder(nn.Module):
    """
    Builds neighbor-temporal edges according to paper formulas 4-6.
    
    Neighbor-temporal edges connect spatially related nodes across adjacent time steps,
    implementing spatial adjacency information with temporal decay and gating mechanisms
    as specified in the paper.
    
    Formula 4: Neighbor-temporal edge identification based on spatial adjacency
    Formula 5: Spatial-temporal weight computation
    Formula 6: Combined spatial-temporal edge weighting with decay
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the neighbor-temporal edge builder.
        
        Args:
            config: Model configuration containing temporal and spatial parameters
        """
        super().__init__()
        self.config = config
        
        # Temporal decay coefficient λ (lambda) from paper
        self.temporal_decay = config.temporal_decay
        
        # Gating threshold for edge creation
        self.gate_threshold = config.gate_threshold
        
        # Maximum temporal distance for edge creation
        self.max_temporal_distance = config.max_temporal_distance
        
        # Spatial-temporal gating function parameters
        # Formula 5: g(h_i^t, h_j^{t+1}) - spatial-temporal gating function
        self.spatial_temporal_gate = nn.Linear(config.hidden_dim * 2, 1)
        self.gate_activation = nn.Sigmoid()
        
        # Spatial adjacency weight computation network
        # Formula 6: Combines spatial adjacency with temporal features
        self.spatial_weight_net = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + 2, config.hidden_dim),  # +2 for spatial weight and time diff
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Spatial attention mechanism for dynamic adjacency weighting
        attention_heads = max(1, min(8, config.hidden_dim // 64))
        self.spatial_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=attention_heads,
            dropout=0.1,
            batch_first=True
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
    
    def compute_spatial_temporal_gating(self, 
                                      source_embeddings: torch.Tensor,
                                      target_embeddings: torch.Tensor,
                                      spatial_mask: torch.Tensor) -> torch.Tensor:
        """
        Compute spatial-temporal gating factor according to formula 5.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, N, D]
            target_embeddings: Target node embeddings [B, T-1, N, D]  
            spatial_mask: Spatial adjacency mask [N, N]
            
        Returns:
            Gating factors [B, T-1, N, N] for all node pairs
        """
        B, T_minus_1, N, D = source_embeddings.shape
        device = source_embeddings.device
        
        # Expand embeddings for pairwise computation
        # source_expanded: [B, T-1, N, 1, D] -> [B, T-1, N, N, D]
        source_expanded = source_embeddings.unsqueeze(3).expand(B, T_minus_1, N, N, D)
        # target_expanded: [B, T-1, 1, N, D] -> [B, T-1, N, N, D]  
        target_expanded = target_embeddings.unsqueeze(2).expand(B, T_minus_1, N, N, D)
        
        # Concatenate for gating computation
        combined = torch.cat([source_expanded, target_expanded], dim=-1)  # [B, T-1, N, N, 2D]
        
        # Apply gating network
        gate_logits = self.spatial_temporal_gate(combined)  # [B, T-1, N, N, 1]
        gate_factors = self.gate_activation(gate_logits.squeeze(-1))  # [B, T-1, N, N]
        
        # Apply spatial mask - only allow edges between spatially adjacent nodes
        spatial_mask_expanded = spatial_mask.unsqueeze(0).unsqueeze(0).expand(B, T_minus_1, N, N)
        gate_factors = gate_factors * spatial_mask_expanded
        
        return gate_factors
    
    def compute_spatial_temporal_weights(self,
                                       source_embeddings: torch.Tensor,
                                       target_embeddings: torch.Tensor,
                                       adjacency_matrix: torch.Tensor,
                                       time_diff: torch.Tensor) -> torch.Tensor:
        """
        Compute spatial-temporal edge weights according to formula 6.
        
        Args:
            source_embeddings: Source node embeddings [B, T-1, N, D]
            target_embeddings: Target node embeddings [B, T-1, N, D]
            adjacency_matrix: Spatial adjacency matrix [N, N]
            time_diff: Time differences [B, T-1]
            
        Returns:
            Spatial-temporal weights [B, T-1, N, N]
        """
        B, T_minus_1, N, D = source_embeddings.shape
        
        # Expand embeddings for pairwise computation
        source_expanded = source_embeddings.unsqueeze(3).expand(B, T_minus_1, N, N, D)
        target_expanded = target_embeddings.unsqueeze(2).expand(B, T_minus_1, N, N, D)
        
        # Expand spatial adjacency weights
        spatial_weights = adjacency_matrix.unsqueeze(0).unsqueeze(0).expand(B, T_minus_1, N, N)
        
        # Expand time differences
        time_diff_expanded = time_diff.unsqueeze(-1).unsqueeze(-1).expand(B, T_minus_1, N, N)
        
        # Concatenate all features for weight computation
        combined_features = torch.cat([
            source_expanded,  # [B, T-1, N, N, D]
            target_expanded,  # [B, T-1, N, N, D]
            spatial_weights.unsqueeze(-1),  # [B, T-1, N, N, 1]
            time_diff_expanded.unsqueeze(-1)  # [B, T-1, N, N, 1]
        ], dim=-1)  # [B, T-1, N, N, 2D+2]
        
        # Compute spatial-temporal weights using the network
        spatial_temporal_weights = self.spatial_weight_net(combined_features)  # [B, T-1, N, N, 1]
        spatial_temporal_weights = spatial_temporal_weights.squeeze(-1)  # [B, T-1, N, N]
        
        return spatial_temporal_weights
    
    def apply_spatial_attention(self,
                              source_embeddings: torch.Tensor,
                              target_embeddings: torch.Tensor,
                              adjacency_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply spatial attention to enhance spatial relationships.
        
        Args:
            source_embeddings: Source embeddings [B, T-1, N, D]
            target_embeddings: Target embeddings [B, T-1, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            
        Returns:
            Tuple of (enhanced_source, enhanced_target) embeddings
        """
        B, T_minus_1, N, D = source_embeddings.shape
        
        # Reshape for attention computation
        source_flat = source_embeddings.reshape(B * T_minus_1, N, D)
        target_flat = target_embeddings.reshape(B * T_minus_1, N, D)
        
        # Create attention mask from adjacency matrix
        # Allow attention only between spatially connected nodes
        attn_mask = (adjacency_matrix == 0).unsqueeze(0).expand(B * T_minus_1, N, N)
        
        # Apply spatial attention to source embeddings
        enhanced_source, _ = self.spatial_attention(
            query=source_flat,
            key=target_flat, 
            value=target_flat,
            attn_mask=attn_mask
        )
        
        # Apply spatial attention to target embeddings  
        enhanced_target, _ = self.spatial_attention(
            query=target_flat,
            key=source_flat,
            value=source_flat,
            attn_mask=attn_mask
        )
        
        # Reshape back to original dimensions
        enhanced_source = enhanced_source.reshape(B, T_minus_1, N, D)
        enhanced_target = enhanced_target.reshape(B, T_minus_1, N, D)
        
        return enhanced_source, enhanced_target
    
    def build_edge_indices(self, 
                          batch_size: int,
                          num_time_steps: int, 
                          num_nodes: int,
                          valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Build edge indices for neighbor-temporal edges.
        
        Args:
            batch_size: Batch size
            num_time_steps: Number of time steps
            num_nodes: Number of nodes
            valid_mask: Mask indicating valid edges [B, T-1, N, N]
            
        Returns:
            Edge indices [2, E] where E is number of valid edges
        """
        device = valid_mask.device
        
        # Create edge indices for all valid neighbor-temporal edges
        edge_list = []
        
        for b in range(batch_size):
            for t in range(num_time_steps - 1):
                for i in range(num_nodes):
                    for j in range(num_nodes):
                        if valid_mask[b, t, i, j] and i != j:  # Exclude self-connections
                            # Source: node i at time t in batch b
                            # Target: node j at time t+1 in batch b
                            source_idx = b * num_time_steps * num_nodes + t * num_nodes + i
                            target_idx = b * num_time_steps * num_nodes + (t + 1) * num_nodes + j
                            
                            edge_list.append([source_idx, target_idx])
        
        if len(edge_list) == 0:
            # Return empty edge index if no valid edges
            return torch.empty((2, 0), dtype=torch.long, device=device)
        
        edge_index = torch.tensor(edge_list, dtype=torch.long, device=device).t()
        return edge_index
    
    def forward(self,
                node_embeddings: torch.Tensor,
                adjacency_matrix: torch.Tensor,
                timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build neighbor-temporal edges according to formulas 4-6.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency matrix [N, N]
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
        
        # Check if adjacency matrix has any connections
        if torch.sum(adjacency_matrix) == 0:
            # No spatial connections, return empty edges
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        # Extract source and target embeddings for adjacent time steps
        source_embeddings = node_embeddings[:, :-1, :, :]  # [B, T-1, N, D]
        target_embeddings = node_embeddings[:, 1:, :, :]   # [B, T-1, N, D]
        
        # Compute time differences between adjacent steps
        time_diff = timestamps[:, 1:] - timestamps[:, :-1]  # [B, T-1]
        
        # Ensure time differences are positive
        time_diff = torch.clamp(time_diff, min=1e-8)
        
        # Apply spatial attention to enhance spatial relationships
        enhanced_source, enhanced_target = self.apply_spatial_attention(
            source_embeddings, target_embeddings, adjacency_matrix
        )
        
        # Compute temporal decay factors
        decay_factors = self.compute_temporal_decay(time_diff)  # [B, T-1]
        
        # Create spatial mask from adjacency matrix (non-zero entries)
        spatial_mask = (adjacency_matrix > 0).float()  # [N, N]
        
        # Compute spatial-temporal gating factors
        gate_factors = self.compute_spatial_temporal_gating(
            enhanced_source, enhanced_target, spatial_mask
        )  # [B, T-1, N, N]
        
        # Compute spatial-temporal weights
        spatial_temporal_weights = self.compute_spatial_temporal_weights(
            enhanced_source, enhanced_target, adjacency_matrix, time_diff
        )  # [B, T-1, N, N]
        
        # Expand decay factors to match node pair dimensions
        decay_factors_expanded = decay_factors.unsqueeze(-1).unsqueeze(-1).expand(B, T - 1, N, N)
        
        # Combine all factors according to formulas 4-6
        # Final weight = spatial_temporal_weight * decay_factor * gate_factor * spatial_adjacency
        adjacency_expanded = adjacency_matrix.unsqueeze(0).unsqueeze(0).expand(B, T - 1, N, N)
        final_weights = (spatial_temporal_weights * 
                        decay_factors_expanded * 
                        gate_factors * 
                        adjacency_expanded)
        
        # Apply gating threshold to determine valid edges
        valid_mask = (gate_factors > self.gate_threshold) & (spatial_mask.unsqueeze(0).unsqueeze(0) > 0)
        
        # Build edge indices for valid edges
        edge_index = self.build_edge_indices(B, T, N, valid_mask)
        
        # Extract weights for valid edges only
        if edge_index.shape[1] > 0:
            # Flatten the final_weights and extract valid ones
            final_weights_flat = final_weights.reshape(-1)  # [B*(T-1)*N*N]
            valid_mask_flat = valid_mask.reshape(-1)  # [B*(T-1)*N*N]
            edge_weights = final_weights_flat[valid_mask_flat]
        else:
            edge_weights = torch.empty(0, device=device)
        
        return edge_index, edge_weights
    
    def get_edge_type(self) -> EdgeType:
        """Get the edge type for neighbor-temporal edges."""
        return EdgeType.NEIGHBOR_TEMPORAL
    
    def validate_inputs(self, 
                       node_embeddings: torch.Tensor,
                       adjacency_matrix: torch.Tensor,
                       timestamps: torch.Tensor) -> None:
        """
        Validate input tensors for neighbor-temporal edge construction.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency matrix [N, N]
            timestamps: Timestamps [B, T]
            
        Raises:
            ValueError: If inputs are invalid
        """
        if len(node_embeddings.shape) != 4:
            raise ValueError(f"node_embeddings must be 4D [B,T,N,D], got {node_embeddings.shape}")
        
        if len(adjacency_matrix.shape) != 2:
            raise ValueError(f"adjacency_matrix must be 2D [N,N], got {adjacency_matrix.shape}")
        
        if len(timestamps.shape) != 2:
            raise ValueError(f"timestamps must be 2D [B,T], got {timestamps.shape}")
        
        B, T, N, D = node_embeddings.shape
        N_adj_1, N_adj_2 = adjacency_matrix.shape
        B_t, T_t = timestamps.shape
        
        if N_adj_1 != N or N_adj_2 != N:
            raise ValueError(f"adjacency_matrix shape {(N_adj_1, N_adj_2)} != ({N}, {N})")
        
        if B != B_t or T != T_t:
            raise ValueError(f"Batch/time dimensions mismatch: embeddings {(B,T)} vs timestamps {(B_t,T_t)}")
        
        if D != self.config.hidden_dim:
            raise ValueError(f"Hidden dimension mismatch: expected {self.config.hidden_dim}, got {D}")
        
        # Check for NaN or Inf values
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            raise ValueError("node_embeddings contains NaN or Inf values")
        
        if torch.isnan(adjacency_matrix).any() or torch.isinf(adjacency_matrix).any():
            raise ValueError("adjacency_matrix contains NaN or Inf values")
        
        if torch.isnan(timestamps).any() or torch.isinf(timestamps).any():
            raise ValueError("timestamps contains NaN or Inf values")
        
        # Check timestamp ordering (should be non-decreasing)
        for b in range(B):
            if not torch.all(timestamps[b, 1:] >= timestamps[b, :-1]):
                raise ValueError(f"Timestamps not non-decreasing in batch {b}")
        
        # Check adjacency matrix properties
        if torch.any(adjacency_matrix < 0):
            raise ValueError("adjacency_matrix contains negative values")
        
        # Check for symmetric adjacency matrix (optional warning)
        if not torch.allclose(adjacency_matrix, adjacency_matrix.t(), atol=1e-6):
            import warnings
            warnings.warn("adjacency_matrix is not symmetric, this may affect spatial relationships")
    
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
            'edge_type': self.get_edge_type().value,
            'spatial_attention_heads': self.spatial_attention.num_heads,
            'spatial_attention_embed_dim': self.spatial_attention.embed_dim
        }