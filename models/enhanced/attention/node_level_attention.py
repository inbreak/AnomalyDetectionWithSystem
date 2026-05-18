"""
Paper-compliant Node-Level Attention Mechanism.

This module implements the enhanced node-level attention mechanism according to
the THeGraL-AD paper requirements. It provides edge type-specific attention weights,
multi-head attention, and proper positional/temporal encoding integration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional, Dict
from enum import Enum

from ...core.data_structures import ModelConfig, EdgeType

# Handle torch_geometric dependency gracefully
try:
    from torch_geometric.utils import scatter, softmax as pyg_softmax
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    import warnings
    warnings.warn("torch_geometric not found, using fallback implementation for attention")


class NodeLevelAttention(nn.Module):
    """
    Paper-compliant node-level attention mechanism with edge type-specific processing.
    
    This implementation provides:
    1. Edge type-specific attention weights for THEG edge types
    2. Multi-head attention mechanism with proper scaling
    3. Positional and temporal encoding integration
    4. Compatibility with self-temporal, neighbor-temporal, and spatial edges
    
    Requirements: FR-3.1
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the node-level attention mechanism.
        
        Args:
            config: Model configuration with attention parameters
        """
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.num_heads = config.num_heads
        self.head_dim = self.hidden_dim // self.num_heads
        self.dropout_rate = getattr(config, 'attention_dropout', 0.1)
        self.attention_temperature = float(getattr(config, 'attention_temperature', 1.0))
        
        # Validate configuration
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(f"hidden_dim {self.hidden_dim} not divisible by num_heads {self.num_heads}")
        
        # Edge type-specific transformations for each THEG edge type
        self.num_edge_types = len(EdgeType)
        self.edge_type_transforms = nn.ModuleDict({
            'self_temporal': nn.Linear(self.hidden_dim, self.hidden_dim),
            'neighbor_temporal': nn.Linear(self.hidden_dim, self.hidden_dim),
            'spatial': nn.Linear(self.hidden_dim, self.hidden_dim)
        })
        
        # Multi-head attention projections
        self.query_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.value_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        
        # Edge type-specific attention weight computation
        self.edge_attention_nets = nn.ModuleDict({
            'self_temporal': nn.Sequential(
                nn.Linear(self.hidden_dim * 2 + self.head_dim, self.head_dim),
                nn.ReLU(),
                nn.Linear(self.head_dim, self.num_heads)
            ),
            'neighbor_temporal': nn.Sequential(
                nn.Linear(self.hidden_dim * 2 + self.head_dim, self.head_dim),
                nn.ReLU(),
                nn.Linear(self.head_dim, self.num_heads)
            ),
            'spatial': nn.Sequential(
                nn.Linear(self.hidden_dim * 2 + self.head_dim, self.head_dim),
                nn.ReLU(),
                nn.Linear(self.head_dim, self.num_heads)
            )
        })
        
        # Positional encoding for temporal information
        self.positional_encoding = PositionalEncoding(
            d_model=self.hidden_dim,
            max_len=1000  # Default max length
        )
        
        # Temporal encoding integration
        self.temporal_encoding = TemporalEncoding(
            d_model=self.hidden_dim,
            temporal_decay=config.temporal_decay
        )
        
        # Output projection and normalization
        self.output_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.layer_norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # Edge attribute integration
        self.edge_attr_projection = nn.Linear(
            self.hidden_dim // 2,  # Default edge attr dim
            self.head_dim
        )
        
        # Scaling factor for attention scores
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
    def get_edge_type_name(self, edge_type: int) -> str:
        """Convert edge type integer to string name."""
        edge_type_map = {
            EdgeType.SELF_TEMPORAL.value: 'self_temporal',
            EdgeType.NEIGHBOR_TEMPORAL.value: 'neighbor_temporal',
            EdgeType.SPATIAL.value: 'spatial'
        }
        return edge_type_map.get(edge_type, 'spatial')  # Default to spatial
    
    def apply_positional_encoding(self, 
                                 x: torch.Tensor,
                                 batch_size: int,
                                 num_time_steps: int,
                                 num_nodes: int) -> torch.Tensor:
        """
        Apply positional encoding to node embeddings.
        
        Args:
            x: Node embeddings [B*T*N, D]
            batch_size: Batch size
            num_time_steps: Number of time steps
            num_nodes: Number of nodes
            
        Returns:
            Positionally encoded embeddings [B*T*N, D]
        """
        # Reshape to [B, T*N, D] for positional encoding
        x_reshaped = x.view(batch_size, num_time_steps * num_nodes, self.hidden_dim)
        
        # Apply positional encoding
        x_encoded = self.positional_encoding(x_reshaped)
        
        # Reshape back to [B*T*N, D]
        return x_encoded.view(batch_size * num_time_steps * num_nodes, self.hidden_dim)
    
    def apply_temporal_encoding(self,
                               x: torch.Tensor,
                               timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply temporal encoding to node embeddings.
        
        Args:
            x: Node embeddings [B*T*N, D]
            timestamps: Optional timestamps for temporal encoding
            
        Returns:
            Temporally encoded embeddings [B*T*N, D]
        """
        return self.temporal_encoding(x, timestamps)
    
    def compute_edge_type_attention(self,
                                  query: torch.Tensor,
                                  key: torch.Tensor,
                                  value: torch.Tensor,
                                  edge_index: torch.Tensor,
                                  edge_attr: torch.Tensor,
                                  edge_type: int,
                                  num_nodes: int) -> torch.Tensor:
        """
        Compute attention for a specific edge type.
        
        Args:
            query: Query embeddings [N, H, D_head]
            key: Key embeddings [N, H, D_head]
            value: Value embeddings [N, H, D_head]
            edge_index: Edge indices [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge type integer
            num_nodes: Number of nodes
            
        Returns:
            Attended embeddings [N, H, D_head]
        """
        if edge_index.shape[1] == 0:
            return torch.zeros_like(value)
        
        edge_type_name = self.get_edge_type_name(edge_type)
        
        # Apply edge type-specific transformation
        edge_transform = self.edge_type_transforms[edge_type_name]
        
        # Get source and target node indices
        src_nodes, tgt_nodes = edge_index[0], edge_index[1]
        
        # Extract source and target features
        src_query = query[src_nodes]  # [E, H, D_head]
        tgt_key = key[tgt_nodes]     # [E, H, D_head]
        src_value = value[src_nodes]  # [E, H, D_head]
        
        # Project edge attributes
        edge_attr_proj = self.edge_attr_projection(edge_attr)  # [E, D_head]
        edge_attr_expanded = edge_attr_proj.unsqueeze(1).expand(-1, self.num_heads, -1)  # [E, H, D_head]
        
        # Compute attention scores for each head
        attention_scores = torch.sum(src_query * tgt_key, dim=-1) * self.scale  # [E, H]
        
        # Integrate edge attributes into attention computation
        edge_features = torch.cat([
            src_query.reshape(-1, self.hidden_dim),  # [E, D]
            tgt_key.reshape(-1, self.hidden_dim),    # [E, D]
            edge_attr_proj                           # [E, D_head]
        ], dim=-1)  # [E, 2D + D_head]
        
        # Compute edge type-specific attention weights
        edge_attention_weights = self.edge_attention_nets[edge_type_name](edge_features)  # [E, H]
        
        # Combine geometric and learned attention
        combined_attention = (attention_scores + edge_attention_weights) / max(self.attention_temperature, 1e-6)
        
        # Apply softmax normalization per target node
        if HAS_TORCH_GEOMETRIC:
            attention_weights = pyg_softmax(
                combined_attention.view(-1),
                tgt_nodes.repeat_interleave(self.num_heads),
                num_nodes=num_nodes
            ).view(-1, self.num_heads)  # [E, H]
        else:
            attention_weights = self._manual_softmax(combined_attention, tgt_nodes, num_nodes)
        
        # Apply attention to values
        weighted_values = src_value * attention_weights.unsqueeze(-1)  # [E, H, D_head]
        
        # Aggregate to target nodes
        if HAS_TORCH_GEOMETRIC:
            aggregated = scatter(
                weighted_values.view(-1, self.head_dim),
                tgt_nodes.repeat_interleave(self.num_heads),
                dim=0,
                dim_size=num_nodes * self.num_heads,
                reduce='sum'
            ).view(num_nodes, self.num_heads, self.head_dim)
        else:
            aggregated = self._manual_scatter(weighted_values, tgt_nodes, num_nodes)
        
        return aggregated
    
    def _manual_softmax(self, 
                       logits: torch.Tensor, 
                       indices: torch.Tensor, 
                       num_nodes: int) -> torch.Tensor:
        """Manual softmax implementation for fallback."""
        E, H = logits.shape
        weights = torch.zeros_like(logits)
        
        for h in range(H):
            for node in range(num_nodes):
                mask = (indices == node)
                if mask.any():
                    node_logits = logits[mask, h]
                    node_weights = F.softmax(node_logits, dim=0)
                    weights[mask, h] = node_weights
        
        return weights
    
    def _manual_scatter(self, 
                       features: torch.Tensor, 
                       indices: torch.Tensor, 
                       num_nodes: int) -> torch.Tensor:
        """Manual scatter implementation for fallback."""
        E, H, D_head = features.shape
        result = torch.zeros(num_nodes, H, D_head, device=features.device)
        
        for node in range(num_nodes):
            mask = (indices == node)
            if mask.any():
                result[node] = features[mask].sum(dim=0)
        
        return result
    
    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                edge_type: torch.Tensor,
                batch_size: Optional[int] = None,
                num_time_steps: Optional[int] = None,
                num_nodes: Optional[int] = None,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply node-level attention mechanism.
        
        Args:
            x: Node embeddings [B*T*N, D] or [N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge types [E]
            batch_size: Batch size (for positional encoding)
            num_time_steps: Number of time steps (for positional encoding)
            num_nodes: Number of nodes per time step
            timestamps: Optional timestamps for temporal encoding
            
        Returns:
            Attended embeddings [B*T*N, D] or [N, D]
        """
        # Validate inputs
        if len(x.shape) != 2:
            raise ValueError(f"Expected 2D input tensor, got shape {x.shape}")
        
        if x.shape[1] != self.hidden_dim:
            raise ValueError(f"Input dimension {x.shape[1]} != hidden_dim {self.hidden_dim}")
        
        total_nodes, _ = x.shape
        residual = x
        
        # Apply positional encoding if batch information is provided
        if batch_size is not None and num_time_steps is not None and num_nodes is not None:
            if total_nodes != batch_size * num_time_steps * num_nodes:
                raise ValueError(f"Total nodes {total_nodes} != B*T*N {batch_size * num_time_steps * num_nodes}")
            x = self.apply_positional_encoding(x, batch_size, num_time_steps, num_nodes)
            effective_num_nodes = total_nodes
        else:
            effective_num_nodes = total_nodes
        
        # Apply temporal encoding
        x = self.apply_temporal_encoding(x, timestamps)
        
        # Project to query, key, value
        query = self.query_projection(x).view(total_nodes, self.num_heads, self.head_dim)
        key = self.key_projection(x).view(total_nodes, self.num_heads, self.head_dim)
        value = self.value_projection(x).view(total_nodes, self.num_heads, self.head_dim)
        
        # Process each edge type separately
        attended_outputs = []
        
        for edge_type_val in torch.unique(edge_type):
            edge_type_mask = (edge_type == edge_type_val)
            
            if not edge_type_mask.any():
                continue
            
            type_edge_index = edge_index[:, edge_type_mask]
            type_edge_attr = edge_attr[edge_type_mask]
            
            # Compute attention for this edge type
            type_output = self.compute_edge_type_attention(
                query, key, value,
                type_edge_index, type_edge_attr,
                edge_type_val.item(), effective_num_nodes
            )
            
            attended_outputs.append(type_output)
        
        # Combine outputs from all edge types
        if attended_outputs:
            # Average across edge types (could also use learned weights)
            combined_output = torch.stack(attended_outputs, dim=0).mean(dim=0)
        else:
            # No edges, return zero attention
            combined_output = torch.zeros(total_nodes, self.num_heads, self.head_dim, device=x.device)
        
        # Reshape and project output
        combined_output = combined_output.view(total_nodes, self.hidden_dim)
        output = self.output_projection(combined_output)
        
        # Apply dropout and residual connection
        output = self.dropout(output)
        output = self.layer_norm(residual + output)
        
        return output
    
    def get_attention_weights(self,
                            x: torch.Tensor,
                            edge_index: torch.Tensor,
                            edge_attr: torch.Tensor,
                            edge_type: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get attention weights for analysis and visualization.
        
        Args:
            x: Node embeddings [N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge types [E]
            
        Returns:
            Dictionary mapping edge type names to attention weights
        """
        attention_weights = {}
        
        # Project to query and key
        query = self.query_projection(x).view(-1, self.num_heads, self.head_dim)
        key = self.key_projection(x).view(-1, self.num_heads, self.head_dim)
        
        for edge_type_val in torch.unique(edge_type):
            edge_type_mask = (edge_type == edge_type_val)
            
            if not edge_type_mask.any():
                continue
            
            edge_type_name = self.get_edge_type_name(edge_type_val.item())
            type_edge_index = edge_index[:, edge_type_mask]
            type_edge_attr = edge_attr[edge_type_mask]
            
            # Compute attention scores
            src_nodes, tgt_nodes = type_edge_index[0], type_edge_index[1]
            src_query = query[src_nodes]
            tgt_key = key[tgt_nodes]
            
            attention_scores = (torch.sum(src_query * tgt_key, dim=-1) * self.scale) / max(self.attention_temperature, 1e-6)
            
            # Apply softmax
            if HAS_TORCH_GEOMETRIC:
                weights = pyg_softmax(
                    attention_scores.view(-1),
                    tgt_nodes.repeat_interleave(self.num_heads),
                    num_nodes=x.shape[0]
                ).view(-1, self.num_heads)
            else:
                weights = self._manual_softmax(attention_scores, tgt_nodes, x.shape[0])
            
            attention_weights[edge_type_name] = weights
        
        return attention_weights


class PositionalEncoding(nn.Module):
    """
    Positional encoding for temporal sequences.
    
    Implements sinusoidal positional encoding to provide position information
    to the attention mechanism.
    """
    
    def __init__(self, d_model: int, max_len: int = 1000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        self.d_model = d_model
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding.
        
        Args:
            x: Input tensor [B, seq_len, d_model]
            
        Returns:
            Positionally encoded tensor [B, seq_len, d_model]
        """
        seq_len = x.shape[1]
        return x + self.pe[:, :seq_len, :]


class TemporalEncoding(nn.Module):
    """
    Temporal encoding for time-aware attention.
    
    Integrates temporal information into node embeddings using
    learnable temporal patterns and decay factors.
    """
    
    def __init__(self, d_model: int, temporal_decay: float = 0.9):
        """
        Initialize temporal encoding.
        
        Args:
            d_model: Model dimension
            temporal_decay: Temporal decay factor
        """
        super().__init__()
        self.d_model = d_model
        self.temporal_decay = temporal_decay
        
        # Learnable temporal embedding
        self.temporal_projection = nn.Linear(1, d_model)
        self.temporal_norm = nn.LayerNorm(d_model)
        
    def forward(self, 
                x: torch.Tensor, 
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply temporal encoding.
        
        Args:
            x: Input embeddings [N, D]
            timestamps: Optional timestamps [N] or [B, T]
            
        Returns:
            Temporally encoded embeddings [N, D]
        """
        N, D = x.shape
        
        if timestamps is None:
            # Use default temporal encoding based on position
            default_times = torch.arange(N, dtype=torch.float, device=x.device)
            temporal_encoding = self.temporal_projection(default_times.unsqueeze(-1))
        else:
            # Use provided timestamps
            if len(timestamps.shape) == 2:
                # Flatten if needed
                timestamps = timestamps.reshape(-1)
            
            # Ensure we have the right number of timestamps
            if timestamps.shape[0] != N:
                # Create appropriate timestamps for each node
                if timestamps.shape[0] == 1:
                    # Single timestamp, repeat for all nodes
                    timestamps = timestamps.repeat(N)
                else:
                    # Multiple timestamps, need to map to nodes
                    # Assume timestamps are [B*T] and we need to expand to [B*T*N]
                    B_times_T = timestamps.shape[0]
                    if N % B_times_T == 0:
                        # Each timestamp applies to N//(B*T) nodes
                        nodes_per_timestep = N // B_times_T
                        timestamps = timestamps.repeat_interleave(nodes_per_timestep)
                    else:
                        # Fallback: use position-based encoding
                        timestamps = torch.arange(N, dtype=torch.float, device=x.device)
            
            # Normalize timestamps to [0, 1] range
            if timestamps.numel() > 1:
                timestamps_norm = (timestamps - timestamps.min()) / (timestamps.max() - timestamps.min() + 1e-8)
            else:
                timestamps_norm = timestamps
            
            temporal_encoding = self.temporal_projection(timestamps_norm.unsqueeze(-1))
        
        # Apply temporal decay
        decay_factor = torch.exp(-self.temporal_decay * torch.arange(N, device=x.device).float())
        temporal_encoding = temporal_encoding * decay_factor.unsqueeze(-1)
        
        # Normalize and add to input
        temporal_encoding = self.temporal_norm(temporal_encoding)
        
        return x + temporal_encoding
