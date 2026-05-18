"""
Enhanced Dual Attention Module.

This module implements the complete dual attention mechanism combining
paper-compliant node-level attention and enhanced semantic-level attention
for temporal heterogeneous graphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List

from ...core.base_classes import BaseAttentionModule
from ...core.data_structures import ModelConfig, EdgeType
from .node_level_attention import NodeLevelAttention
from .semantic_level_attention import SemanticLevelAttention


class DualAttentionModule(BaseAttentionModule):
    """
    Enhanced dual attention module implementing both node-level and semantic-level attention.
    
    This module provides:
    1. Paper-compliant node-level attention with edge type-specific processing
    2. Enhanced semantic-level attention with relation type aggregation
    3. Proper integration and balancing between attention mechanisms
    4. Support for temporal heterogeneous graph structures
    
    Requirements: FR-3.1, FR-3.2
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the dual attention module.
        
        Args:
            config: Model configuration with attention parameters
        """
        super().__init__(config)
        
        # Node-level attention mechanism
        self.node_attention = NodeLevelAttention(config)
        
        # Semantic-level attention mechanism  
        self.semantic_attention = SemanticLevelAttention(config)
        
        # Attention fusion mechanism
        self.attention_fusion = AttentionFusion(config)
        
        # Output projection and normalization
        self.output_projection = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.layer_norm = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(getattr(config, 'attention_dropout', 0.1))
        
        # Learnable attention weights for balancing node vs semantic attention
        self.attention_balance = nn.Parameter(torch.tensor([0.5, 0.5]))
        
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
        Apply dual attention mechanism to graph embeddings.
        
        Args:
            x: Node embeddings [B*T*N, D] or [N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge types [E]
            batch_size: Batch size (for reshaping)
            num_time_steps: Number of time steps
            num_nodes: Number of nodes per time step
            timestamps: Optional timestamps for temporal encoding
            
        Returns:
            Attended embeddings [B*T*N, D] or [N, D]
        """
        # Store residual connection
        residual = x
        
        # Apply node-level attention
        node_attended = self.node_attention(
            x, edge_index, edge_attr, edge_type,
            batch_size, num_time_steps, num_nodes, timestamps
        )

        # Chapter 3 ablation: homogeneous graph variant removes heterogeneous semantic aggregation.
        if getattr(self.config, 'use_homogeneous_graph', False):
            output = self.output_projection(node_attended)
            output = self.dropout(output)
            return self.layer_norm(residual + output)
        
        # Apply semantic-level attention
        semantic_attended = self.semantic_attention(
            x, edge_index, edge_attr, edge_type,
            batch_size, num_time_steps, num_nodes
        )
        
        # Fuse attention outputs
        fused_output = self.attention_fusion(
            node_attended, semantic_attended, edge_type
        )
        
        # Apply output projection
        output = self.output_projection(fused_output)
        output = self.dropout(output)
        
        # Residual connection and layer normalization
        output = self.layer_norm(residual + output)
        
        return output
    
    def get_attention_statistics(self,
                               x: torch.Tensor,
                               edge_index: torch.Tensor,
                               edge_attr: torch.Tensor,
                               edge_type: torch.Tensor) -> Dict:
        """
        Get attention statistics for analysis and debugging.
        
        Args:
            x: Node embeddings [N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_attr_dim]
            edge_type: Edge types [E]
            
        Returns:
            Dictionary with attention statistics
        """
        # Get node-level attention weights
        node_weights = self.node_attention.get_attention_weights(
            x, edge_index, edge_attr, edge_type
        )
        
        # Get semantic-level attention weights
        semantic_weights = self.semantic_attention.get_attention_weights(
            x, edge_type
        )
        
        # Get attention balance
        balance_weights = F.softmax(self.attention_balance, dim=0)
        
        return {
            'node_attention_weights': node_weights,
            'semantic_attention_weights': semantic_weights,
            'attention_balance': {
                'node_weight': balance_weights[0].item(),
                'semantic_weight': balance_weights[1].item()
            },
            'edge_type_distribution': {
                edge_type_name: (edge_type == edge_type_val).sum().item()
                for edge_type_val, edge_type_name in [
                    (EdgeType.SELF_TEMPORAL.value, 'self_temporal'),
                    (EdgeType.NEIGHBOR_TEMPORAL.value, 'neighbor_temporal'),
                    (EdgeType.SPATIAL.value, 'spatial')
                ]
            }
        }


class AttentionFusion(nn.Module):
    """
    Attention fusion mechanism for combining node-level and semantic-level attention outputs.
    
    This module learns how to optimally combine the outputs from different attention
    mechanisms based on the graph structure and edge types.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize attention fusion mechanism.
        
        Args:
            config: Model configuration
        """
        super().__init__()
        self.hidden_dim = config.hidden_dim
        
        # Fusion strategies
        self.fusion_strategy = getattr(config, 'attention_fusion_strategy', 'learned_weighted')
        
        if self.fusion_strategy == 'learned_weighted':
            # Learnable fusion weights based on input features
            self.fusion_net = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 2),
                nn.Softmax(dim=-1)
            )
        elif self.fusion_strategy == 'gated':
            # Gated fusion mechanism
            self.gate_net = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.Sigmoid()
            )
        elif self.fusion_strategy == 'attention':
            # Attention-based fusion
            self.attention_net = nn.MultiheadAttention(
                embed_dim=self.hidden_dim,
                num_heads=max(1, self.hidden_dim // 64),
                batch_first=True
            )
        
        # Edge type-specific fusion weights
        self.edge_type_fusion = nn.ModuleDict({
            'self_temporal': nn.Linear(2, 2),
            'neighbor_temporal': nn.Linear(2, 2),
            'spatial': nn.Linear(2, 2)
        })
        
    def forward(self,
                node_output: torch.Tensor,
                semantic_output: torch.Tensor,
                edge_type: torch.Tensor) -> torch.Tensor:
        """
        Fuse node-level and semantic-level attention outputs.
        
        Args:
            node_output: Node attention output [N, D]
            semantic_output: Semantic attention output [N, D]
            edge_type: Edge types for context [E]
            
        Returns:
            Fused attention output [N, D]
        """
        if self.fusion_strategy == 'simple_average':
            return (node_output + semantic_output) / 2
        
        elif self.fusion_strategy == 'learned_weighted':
            # Concatenate outputs for fusion network
            combined = torch.cat([node_output, semantic_output], dim=-1)
            fusion_weights = self.fusion_net(combined)  # [N, 2]
            
            # Apply weights
            fused = (fusion_weights[:, 0:1] * node_output + 
                    fusion_weights[:, 1:2] * semantic_output)
            
        elif self.fusion_strategy == 'gated':
            # Gated fusion
            combined = torch.cat([node_output, semantic_output], dim=-1)
            gate = self.gate_net(combined)  # [N, D]
            
            fused = gate * node_output + (1 - gate) * semantic_output
            
        elif self.fusion_strategy == 'attention':
            # Attention-based fusion
            # Stack outputs as sequence
            stacked = torch.stack([node_output, semantic_output], dim=1)  # [N, 2, D]
            
            # Apply self-attention
            attended, _ = self.attention_net(stacked, stacked, stacked)
            
            # Average across attention outputs
            fused = attended.mean(dim=1)  # [N, D]
            
        else:
            # Default to simple average
            fused = (node_output + semantic_output) / 2
        
        return fused
    
    def get_fusion_weights(self,
                          node_output: torch.Tensor,
                          semantic_output: torch.Tensor) -> torch.Tensor:
        """
        Get fusion weights for analysis.
        
        Args:
            node_output: Node attention output [N, D]
            semantic_output: Semantic attention output [N, D]
            
        Returns:
            Fusion weights [N, 2]
        """
        if self.fusion_strategy == 'learned_weighted':
            combined = torch.cat([node_output, semantic_output], dim=-1)
            return self.fusion_net(combined)
        else:
            # Return equal weights for other strategies
            N = node_output.shape[0]
            return torch.ones(N, 2, device=node_output.device) * 0.5
