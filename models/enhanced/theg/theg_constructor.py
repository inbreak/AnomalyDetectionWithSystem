"""
Temporal Heterogeneous Evolving Graph (THEG) Constructor.

This module implements the complete THEG constructor that builds temporal
heterogeneous evolving graphs with self-temporal and neighbor-temporal edges
according to the paper formulas.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, Dict, List
import warnings

from ...core.base_classes import BaseTHEGConstructor
from ...core.data_structures import ModelConfig, EdgeType, THEGData
from .self_temporal_edge_builder import SelfTemporalEdgeBuilder
from .neighbor_temporal_edge_builder import NeighborTemporalEdgeBuilder
from .dynamic_graph_evolution import DynamicGraphEvolution


class THEGConstructor(BaseTHEGConstructor):
    """
    Complete THEG constructor implementing paper formulas 2-6.
    
    This class builds temporal heterogeneous evolving graphs by:
    1. Creating self-temporal edges (formulas 2-3)
    2. Creating neighbor-temporal edges (formulas 4-6) 
    3. Managing dynamic graph evolution
    
    The constructor ensures proper temporal decay, gating mechanisms,
    and maintains graph connectivity and stability.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the THEG constructor.
        
        Args:
            config: Model configuration with THEG parameters
        """
        super().__init__(config)
        
        # Self-temporal edge builder (formulas 2-3)
        self.self_temporal_builder = SelfTemporalEdgeBuilder(config)
        
        # Neighbor-temporal edge builder (formulas 4-6)
        self.neighbor_temporal_builder = NeighborTemporalEdgeBuilder(config)
        
        # Dynamic graph evolution mechanism (FR-1.3)
        self.dynamic_evolution = DynamicGraphEvolution(config)
        
        # Edge type embeddings for different edge types
        self.edge_type_embeddings = nn.Embedding(
            num_embeddings=len(EdgeType),
            embedding_dim=config.hidden_dim // 4
        )
        
        # Edge attribute projection
        self.edge_attr_projection = nn.Linear(
            config.hidden_dim // 4 + 1,  # embedding + weight
            config.hidden_dim // 2
        )
        
        # Evolution control parameters
        self.enable_evolution = True
        self.evolution_frequency = 1  # Apply evolution every N forward passes
        self._evolution_counter = 0
        
    def build_self_temporal_edges(self,
                                 node_embeddings: torch.Tensor,
                                 timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build self-temporal edges according to formulas 2-3.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        return self.self_temporal_builder(node_embeddings, timestamps)
    
    def build_neighbor_temporal_edges(self,
                                     node_embeddings: torch.Tensor,
                                     adjacency_matrix: torch.Tensor,
                                     timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build neighbor-temporal edges according to formulas 4-6.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        return self.neighbor_temporal_builder(node_embeddings, adjacency_matrix, timestamps)
    
    def build_spatial_edges(self,
                           adjacency_matrix: torch.Tensor,
                           num_time_steps: int,
                           batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build spatial edges from adjacency matrix for all time steps.
        
        Args:
            adjacency_matrix: Spatial adjacency matrix [N, N]
            num_time_steps: Number of time steps
            batch_size: Batch size
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        device = adjacency_matrix.device
        N = adjacency_matrix.shape[0]
        
        # Find non-zero entries in adjacency matrix
        spatial_edges = torch.nonzero(adjacency_matrix, as_tuple=False)  # [E_spatial, 2]
        
        if spatial_edges.shape[0] == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        # Replicate spatial edges for all time steps and batches
        edge_list = []
        weight_list = []
        
        for b in range(batch_size):
            for t in range(num_time_steps):
                for edge_idx in range(spatial_edges.shape[0]):
                    src, tgt = spatial_edges[edge_idx]
                    
                    # Convert to global indices
                    src_global = b * num_time_steps * N + t * N + src
                    tgt_global = b * num_time_steps * N + t * N + tgt
                    
                    edge_list.append([src_global, tgt_global])
                    weight_list.append(adjacency_matrix[src, tgt].item())
        
        if len(edge_list) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device), \
                   torch.empty(0, device=device)
        
        edge_index = torch.tensor(edge_list, dtype=torch.long, device=device).t()
        edge_weights = torch.tensor(weight_list, device=device)
        
        return edge_index, edge_weights
    
    def create_edge_attributes(self,
                              edge_weights: torch.Tensor,
                              edge_types: torch.Tensor) -> torch.Tensor:
        """
        Create edge attributes from weights and types.
        
        Args:
            edge_weights: Edge weights [E]
            edge_types: Edge type indices [E]
            
        Returns:
            Edge attributes [E, edge_attr_dim]
        """
        if len(edge_weights) == 0:
            return torch.empty((0, self.config.hidden_dim // 2), device=edge_weights.device)
        
        # Get edge type embeddings
        type_embeddings = self.edge_type_embeddings(edge_types)  # [E, embed_dim]
        
        # Combine with weights
        weights_expanded = edge_weights.unsqueeze(-1)  # [E, 1]
        combined = torch.cat([type_embeddings, weights_expanded], dim=-1)  # [E, embed_dim + 1]
        
        # Project to final edge attribute dimension
        edge_attr = self.edge_attr_projection(combined)  # [E, edge_attr_dim]
        
        return edge_attr
    
    def enable_dynamic_evolution(self, enable: bool = True):
        """
        Enable or disable dynamic graph evolution.
        
        Args:
            enable: Whether to enable dynamic evolution
        """
        self.enable_evolution = enable
    
    def set_evolution_frequency(self, frequency: int):
        """
        Set how often dynamic evolution is applied.
        
        Args:
            frequency: Apply evolution every N forward passes
        """
        if frequency < 1:
            raise ValueError("Evolution frequency must be >= 1")
        self.evolution_frequency = frequency
    
    def apply_dynamic_evolution(self,
                              node_embeddings: torch.Tensor,
                              edge_index: torch.Tensor,
                              edge_weights: torch.Tensor,
                              edge_types: torch.Tensor,
                              adjacency_matrix: torch.Tensor,
                              timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply dynamic graph evolution to update graph structure.
        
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
        if not self.enable_evolution:
            return edge_index, edge_weights, edge_types
        
        # Check if we should apply evolution this iteration
        self._evolution_counter += 1
        if self._evolution_counter % self.evolution_frequency != 0:
            return edge_index, edge_weights, edge_types
        
        # Apply dynamic evolution
        return self.dynamic_evolution(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
    
    def forward(self,
                node_embeddings: torch.Tensor,
                adjacency_matrix: torch.Tensor,
                timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Construct temporal heterogeneous evolving graph.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_attr, edge_type)
        """
        # Validate inputs
        self._validate_inputs(node_embeddings, adjacency_matrix, timestamps)
        
        B, T, N, D = node_embeddings.shape
        device = node_embeddings.device
        
        # Build different types of edges
        edge_indices = []
        edge_weights_list = []
        edge_types_list = []
        
        # 1. Build self-temporal edges (formulas 2-3)
        self_temp_edges, self_temp_weights = self.build_self_temporal_edges(
            node_embeddings, timestamps
        )
        
        if self_temp_edges.shape[1] > 0:
            edge_indices.append(self_temp_edges)
            edge_weights_list.append(self_temp_weights)
            edge_types_list.append(
                torch.full((self_temp_edges.shape[1],), 
                          EdgeType.SELF_TEMPORAL.value, 
                          dtype=torch.long, device=device)
            )
        
        # 2. Build neighbor-temporal edges (formulas 4-6)
        neighbor_temp_edges, neighbor_temp_weights = self.build_neighbor_temporal_edges(
            node_embeddings, adjacency_matrix, timestamps
        )
        
        if neighbor_temp_edges.shape[1] > 0:
            edge_indices.append(neighbor_temp_edges)
            edge_weights_list.append(neighbor_temp_weights)
            edge_types_list.append(
                torch.full((neighbor_temp_edges.shape[1],), 
                          EdgeType.NEIGHBOR_TEMPORAL.value, 
                          dtype=torch.long, device=device)
            )
        
        # 3. Build spatial edges (replicated across time steps)
        spatial_edges, spatial_weights = self.build_spatial_edges(
            adjacency_matrix, T, B
        )
        
        if spatial_edges.shape[1] > 0:
            edge_indices.append(spatial_edges)
            edge_weights_list.append(spatial_weights)
            edge_types_list.append(
                torch.full((spatial_edges.shape[1],), 
                          EdgeType.SPATIAL.value, 
                          dtype=torch.long, device=device)
            )
        
        # Combine all edges
        if len(edge_indices) == 0:
            # No edges found - return empty tensors
            return (torch.empty((2, 0), dtype=torch.long, device=device),
                    torch.empty((0, self.config.hidden_dim // 2), device=device),
                    torch.empty(0, dtype=torch.long, device=device))
        
        # Concatenate all edge information
        combined_edge_index = torch.cat(edge_indices, dim=1)  # [2, total_E]
        combined_edge_weights = torch.cat(edge_weights_list, dim=0)  # [total_E]
        combined_edge_types = torch.cat(edge_types_list, dim=0)  # [total_E]
        
        # Create edge attributes
        edge_attr = self.create_edge_attributes(combined_edge_weights, combined_edge_types)
        
        # Apply dynamic graph evolution if enabled
        if self.enable_evolution and self.training:
            combined_edge_index, combined_edge_weights, combined_edge_types = self.apply_dynamic_evolution(
                node_embeddings, combined_edge_index, combined_edge_weights, combined_edge_types,
                adjacency_matrix, timestamps
            )
            
            # Recreate edge attributes after evolution
            edge_attr = self.create_edge_attributes(combined_edge_weights, combined_edge_types)
        
        return combined_edge_index, edge_attr, combined_edge_types
    
    def _validate_inputs(self,
                        node_embeddings: torch.Tensor,
                        adjacency_matrix: torch.Tensor,
                        timestamps: torch.Tensor) -> None:
        """
        Validate input tensors.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Time stamps [B, T]
            
        Raises:
            ValueError: If inputs are invalid
        """
        # Validate node embeddings
        if len(node_embeddings.shape) != 4:
            raise ValueError(f"node_embeddings must be 4D [B,T,N,D], got {node_embeddings.shape}")
        
        B, T, N, D = node_embeddings.shape
        
        # Validate adjacency matrix
        if len(adjacency_matrix.shape) != 2:
            raise ValueError(f"adjacency_matrix must be 2D [N,N], got {adjacency_matrix.shape}")
        
        if adjacency_matrix.shape[0] != N or adjacency_matrix.shape[1] != N:
            raise ValueError(f"adjacency_matrix shape {adjacency_matrix.shape} != ({N},{N})")
        
        # Validate timestamps
        if len(timestamps.shape) != 2:
            raise ValueError(f"timestamps must be 2D [B,T], got {timestamps.shape}")
        
        if timestamps.shape[0] != B or timestamps.shape[1] != T:
            raise ValueError(f"timestamps shape {timestamps.shape} != ({B},{T})")
        
        # Validate hidden dimension
        if D != self.config.hidden_dim:
            raise ValueError(f"Hidden dimension mismatch: expected {self.config.hidden_dim}, got {D}")
        
        # Check for NaN/Inf values
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            raise ValueError("node_embeddings contains NaN or Inf values")
        
        if torch.isnan(adjacency_matrix).any() or torch.isinf(adjacency_matrix).any():
            raise ValueError("adjacency_matrix contains NaN or Inf values")
        
        if torch.isnan(timestamps).any() or torch.isinf(timestamps).any():
            raise ValueError("timestamps contains NaN or Inf values")
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the THEG constructor.
        
        Returns:
            Dictionary with constructor statistics
        """
        stats = {
            'config': {
                'temporal_decay': self.config.temporal_decay,
                'gate_threshold': self.config.gate_threshold,
                'max_temporal_distance': self.config.max_temporal_distance,
                'hidden_dim': self.config.hidden_dim
            },
            'components': {
                'self_temporal_builder': self.self_temporal_builder.get_statistics(),
                'neighbor_temporal_builder': self.neighbor_temporal_builder.get_statistics(),
                'edge_types': [e.value for e in EdgeType]
            },
            'dynamic_evolution': {
                'enabled': self.enable_evolution,
                'frequency': self.evolution_frequency,
                'counter': self._evolution_counter,
                'statistics': self.dynamic_evolution.get_statistics()
            }
        }
        return stats
    
    def create_theg_data(self,
                        node_features: torch.Tensor,
                        node_types: torch.Tensor,
                        adjacency_matrix: torch.Tensor,
                        timestamps: torch.Tensor,
                        node_embeddings: torch.Tensor) -> THEGData:
        """
        Create complete THEG data structure.
        
        Args:
            node_features: Original node features [B, T, N, F]
            node_types: Node type indices [N]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Timestamps [B, T]
            node_embeddings: Encoded node embeddings [B, T, N, D]
            
        Returns:
            Complete THEGData structure
        """
        # Build graph structure
        edge_index, edge_attr, edge_type = self.forward(
            node_embeddings, adjacency_matrix, timestamps
        )
        
        # Create THEG data structure
        theg_data = THEGData(
            node_features=node_features,
            node_types=node_types,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_type=edge_type,
            timestamps=timestamps
        )
        
        return theg_data