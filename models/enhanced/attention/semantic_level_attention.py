"""
Enhanced Semantic-Level Attention Mechanism.

This module implements the enhanced semantic-level attention mechanism with
relation type aggregation, cross-temporal semantic propagation, and dynamic
weight adjustment based on graph evolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List

from ...core.data_structures import ModelConfig, EdgeType


class SemanticLevelAttention(nn.Module):
    """
    Enhanced semantic-level attention mechanism with relation type aggregation.
    
    This implementation provides:
    1. Relation type semantic aggregation for different edge types
    2. Cross-temporal semantic propagation
    3. Dynamic weight adjustment based on graph evolution
    4. Integration with THEG edge types
    
    Requirements: FR-3.2
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the semantic-level attention mechanism.
        
        Args:
            config: Model configuration with attention parameters
        """
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.num_edge_types = len(EdgeType)
        self.dropout_rate = getattr(config, 'attention_dropout', 0.1)
        
        # Edge type semantic embeddings
        self.edge_type_embeddings = nn.Embedding(
            num_embeddings=self.num_edge_types,
            embedding_dim=self.hidden_dim // 4
        )
        
        # Relation type-specific semantic projections
        self.semantic_projections = nn.ModuleDict({
            'self_temporal': nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim)
            ),
            'neighbor_temporal': nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim)
            ),
            'spatial': nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(self.hidden_dim, self.hidden_dim)
            )
        })
        
        # Cross-temporal semantic propagation
        self.temporal_propagation = TemporalSemanticPropagation(config)
        
        # Dynamic weight adjustment network
        self.dynamic_weight_net = nn.Sequential(
            nn.Linear(self.hidden_dim + self.num_edge_types, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, self.num_edge_types),
            nn.Softmax(dim=-1)
        )
        
        # Semantic attention computation
        self.semantic_attention_net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, self.num_edge_types)
        )
        
        # Output fusion and normalization
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate)
        )
        
        self.layer_norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        
    def get_edge_type_name(self, edge_type: int) -> str:
        """Convert edge type integer to string name."""
        edge_type_map = {
            EdgeType.SELF_TEMPORAL.value: 'self_temporal',
            EdgeType.NEIGHBOR_TEMPORAL.value: 'neighbor_temporal',
            EdgeType.SPATIAL.value: 'spatial'
        }
        return edge_type_map.get(edge_type, 'spatial')
    
    def compute_edge_type_distribution(self, edge_type: torch.Tensor) -> torch.Tensor:
        """
        Compute the distribution of edge types in the current graph.
        
        Args:
            edge_type: Edge types [E]
            
        Returns:
            Edge type distribution [num_edge_types]
        """
        if len(edge_type) == 0:
            return torch.ones(self.num_edge_types, device=edge_type.device) / self.num_edge_types
        
        distribution = torch.zeros(self.num_edge_types, device=edge_type.device)
        
        for i in range(self.num_edge_types):
            count = (edge_type == i).sum().float()
            distribution[i] = count
        
        # Normalize to get distribution
        total = distribution.sum()
        if total > 0:
            distribution = distribution / total
        else:
            distribution = torch.ones(self.num_edge_types, device=edge_type.device) / self.num_edge_types
        
        return distribution
    
    def apply_relation_type_projections(self, 
                                      x: torch.Tensor,
                                      edge_type: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Apply relation type-specific semantic projections.
        
        Args:
            x: Node embeddings [N, D]
            edge_type: Edge types [E]
            
        Returns:
            Dictionary mapping edge type names to projected embeddings
        """
        projected_embeddings = {}
        
        for edge_type_val in range(self.num_edge_types):
            edge_type_name = self.get_edge_type_name(edge_type_val)
            
            # Apply semantic projection for this edge type
            projected = self.semantic_projections[edge_type_name](x)
            projected_embeddings[edge_type_name] = projected
        
        return projected_embeddings
    
    def compute_semantic_attention_weights(self,
                                         x: torch.Tensor,
                                         edge_type: torch.Tensor) -> torch.Tensor:
        """
        Compute semantic attention weights based on node features and edge type distribution.
        
        Args:
            x: Node embeddings [N, D]
            edge_type: Edge types [E]
            
        Returns:
            Semantic attention weights [N, num_edge_types]
        """
        N = x.shape[0]
        
        # Compute edge type distribution
        edge_type_dist = self.compute_edge_type_distribution(edge_type)
        
        # Expand distribution to match node dimensions
        edge_type_dist_expanded = edge_type_dist.unsqueeze(0).expand(N, -1)  # [N, num_edge_types]
        
        # Concatenate node features with edge type distribution
        combined_features = torch.cat([x, edge_type_dist_expanded], dim=-1)  # [N, D + num_edge_types]
        
        # Compute dynamic weights
        dynamic_weights = self.dynamic_weight_net(combined_features)  # [N, num_edge_types]
        
        # Compute semantic attention weights
        semantic_logits = self.semantic_attention_net(x)  # [N, num_edge_types]
        semantic_weights = F.softmax(semantic_logits, dim=-1)  # [N, num_edge_types]
        
        # Combine dynamic and semantic weights
        combined_weights = dynamic_weights * semantic_weights
        
        # Renormalize
        combined_weights = combined_weights / (combined_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        return combined_weights
    
    def aggregate_semantic_embeddings(self,
                                    projected_embeddings: Dict[str, torch.Tensor],
                                    attention_weights: torch.Tensor) -> torch.Tensor:
        """
        Aggregate semantic embeddings using attention weights.
        
        Args:
            projected_embeddings: Dictionary of projected embeddings
            attention_weights: Attention weights [N, num_edge_types]
            
        Returns:
            Aggregated semantic embeddings [N, D]
        """
        N, D = next(iter(projected_embeddings.values())).shape
        
        # Stack all projected embeddings
        edge_type_names = ['self_temporal', 'neighbor_temporal', 'spatial']
        stacked_embeddings = torch.stack([
            projected_embeddings[name] for name in edge_type_names
        ], dim=1)  # [N, num_edge_types, D]
        
        # Apply attention weights
        weighted_embeddings = stacked_embeddings * attention_weights.unsqueeze(-1)  # [N, num_edge_types, D]
        
        # Sum across edge types
        aggregated = weighted_embeddings.sum(dim=1)  # [N, D]
        
        return aggregated
    
    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                edge_type: torch.Tensor,
                batch_size: Optional[int] = None,
                num_time_steps: Optional[int] = None,
                num_nodes: Optional[int] = None) -> torch.Tensor:
        """
        Apply semantic-level attention mechanism.
        
        Args:
            x: Node embeddings [B*T*N, D] or [N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge types [E]
            batch_size: Batch size (for temporal propagation)
            num_time_steps: Number of time steps
            num_nodes: Number of nodes per time step
            
        Returns:
            Semantically attended embeddings [B*T*N, D] or [N, D]
        """
        # Store residual connection
        residual = x
        
        # Apply cross-temporal semantic propagation if temporal structure is available
        if (batch_size is not None and num_time_steps is not None and 
            num_nodes is not None and num_time_steps > 1):
            x = self.temporal_propagation(x, batch_size, num_time_steps, num_nodes)
        
        # Apply relation type-specific projections
        projected_embeddings = self.apply_relation_type_projections(x, edge_type)
        
        # Compute semantic attention weights
        attention_weights = self.compute_semantic_attention_weights(x, edge_type)
        
        # Aggregate semantic embeddings
        aggregated = self.aggregate_semantic_embeddings(projected_embeddings, attention_weights)
        
        # Apply fusion layer
        output = self.fusion_layer(aggregated)
        output = self.dropout(output)
        
        # Residual connection and layer normalization
        output = self.layer_norm(residual + output)
        
        return output
    
    def get_attention_weights(self, 
                            x: torch.Tensor,
                            edge_type: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get semantic attention weights for analysis.
        
        Args:
            x: Node embeddings [N, D]
            edge_type: Edge types [E]
            
        Returns:
            Dictionary with attention weights and statistics
        """
        # Compute attention weights
        attention_weights = self.compute_semantic_attention_weights(x, edge_type)
        
        # Compute edge type distribution
        edge_type_dist = self.compute_edge_type_distribution(edge_type)
        
        return {
            'semantic_attention_weights': attention_weights,
            'edge_type_distribution': edge_type_dist,
            'mean_attention_per_type': attention_weights.mean(dim=0),
            'std_attention_per_type': attention_weights.std(dim=0)
        }


class TemporalSemanticPropagation(nn.Module):
    """
    Cross-temporal semantic propagation mechanism.
    
    This module implements semantic information propagation across time steps
    to capture temporal dependencies in semantic relationships.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize temporal semantic propagation.
        
        Args:
            config: Model configuration
        """
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.temporal_decay = config.temporal_decay
        
        # Temporal propagation network
        self.temporal_net = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True
        )
        
        # Temporal attention for selective propagation
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=max(1, self.hidden_dim // 64),
            batch_first=True
        )
        
        # Temporal gating mechanism
        self.temporal_gate = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.Sigmoid()
        )
        
    def forward(self,
                x: torch.Tensor,
                batch_size: int,
                num_time_steps: int,
                num_nodes: int) -> torch.Tensor:
        """
        Apply cross-temporal semantic propagation.
        
        Args:
            x: Node embeddings [B*T*N, D]
            batch_size: Batch size
            num_time_steps: Number of time steps
            num_nodes: Number of nodes per time step
            
        Returns:
            Temporally propagated embeddings [B*T*N, D]
        """
        # Reshape to [B, T, N, D]
        x_reshaped = x.view(batch_size, num_time_steps, num_nodes, self.hidden_dim)
        
        # Process each node across time steps
        propagated_nodes = []
        
        for n in range(num_nodes):
            # Extract temporal sequence for node n: [B, T, D]
            node_sequence = x_reshaped[:, :, n, :]
            
            # Apply temporal propagation
            propagated_sequence, _ = self.temporal_net(node_sequence)
            
            # Apply temporal attention
            attended_sequence, _ = self.temporal_attention(
                propagated_sequence, propagated_sequence, propagated_sequence
            )
            
            # Apply temporal gating
            combined = torch.cat([node_sequence, attended_sequence], dim=-1)
            gate = self.temporal_gate(combined)
            
            # Gated combination
            final_sequence = gate * attended_sequence + (1 - gate) * node_sequence
            
            propagated_nodes.append(final_sequence)
        
        # Stack and reshape back to [B*T*N, D]
        propagated = torch.stack(propagated_nodes, dim=2)  # [B, T, N, D]
        return propagated.view(batch_size * num_time_steps * num_nodes, self.hidden_dim)