"""
True Heterogeneous Node Encoder Implementation.

This module implements the heterogeneous node encoder that distinguishes between
continuous and discrete feature nodes with separate encoding pathways and 
node type-aware processing according to the THeGraL-AD paper requirements.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Tuple
import math

from ..core.base_classes import BaseHeterogeneousEncoder
from ..core.data_structures import ModelConfig, NodeTypeRegistry, NodeType


class NodeTypeAwareEmbedding(nn.Module):
    """
    Node type-aware embedding layer that applies different transformations
    based on node types (continuous vs discrete).
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 node_type_embedding_dim: int = 32):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.node_type_embedding_dim = node_type_embedding_dim
        
        # Separate pathways for continuous and discrete features
        self.continuous_pathway = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        self.discrete_pathway = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),  # Different activation for discrete features
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Type-specific transformations
        self.continuous_transform = nn.Sequential(
            nn.Linear(hidden_dim + node_type_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.discrete_transform = nn.Sequential(
            nn.Linear(hidden_dim + node_type_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
    def forward(self, 
                x: torch.Tensor,
                node_type_mask: torch.Tensor,
                type_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Apply node type-aware encoding.
        
        Args:
            x: Input features [B, T, N, F]
            node_type_mask: Node type mask [N, 2] (continuous, discrete)
            type_embeddings: Type embeddings [2, embedding_dim]
            
        Returns:
            Encoded features [B, T, N, D]
        """
        B, T, N, F = x.shape
        
        # Reshape for processing: [B*T*N, F]
        x_flat = x.view(-1, F)
        
        # Process through both pathways
        continuous_encoded = self.continuous_pathway(x_flat)  # [B*T*N, D]
        discrete_encoded = self.discrete_pathway(x_flat)      # [B*T*N, D]
        
        # Reshape back: [B*T, N, D]
        continuous_encoded = continuous_encoded.view(B*T, N, -1)
        discrete_encoded = discrete_encoded.view(B*T, N, -1)
        
        # Get type embeddings for each node
        continuous_mask = node_type_mask[:, 0]  # [N]
        discrete_mask = node_type_mask[:, 1]    # [N]
        
        # Broadcast type embeddings: [N, embedding_dim]
        node_type_emb = (continuous_mask.unsqueeze(-1) * type_embeddings[0] + 
                        discrete_mask.unsqueeze(-1) * type_embeddings[1])
        
        # Expand for batch and time: [B*T, N, embedding_dim]
        node_type_emb = node_type_emb.unsqueeze(0).expand(B*T, -1, -1)
        
        # Combine encoded features with type embeddings
        continuous_combined = torch.cat([continuous_encoded, node_type_emb], dim=-1)
        discrete_combined = torch.cat([discrete_encoded, node_type_emb], dim=-1)
        
        # Apply type-specific transformations
        continuous_final = self.continuous_transform(continuous_combined)
        discrete_final = self.discrete_transform(discrete_combined)
        
        # Select appropriate encoding based on node type
        # [B*T, N, D]
        output = (continuous_mask.unsqueeze(0).unsqueeze(-1) * continuous_final + 
                 discrete_mask.unsqueeze(0).unsqueeze(-1) * discrete_final)
        
        # Reshape back to original: [B, T, N, D]
        output = output.view(B, T, N, -1)
        
        return output


class HeterogeneousNodeEncoder(BaseHeterogeneousEncoder):
    """
    True heterogeneous node encoder that implements separate encoding pathways
    for continuous and discrete feature nodes with learnable transformations.
    
    This implementation addresses the paper requirement for true heterogeneous
    processing that distinguishes between different node types throughout
    the forward pass.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        self.node_type_embedding_dim = config.node_type_embedding_dim
        
        # Node type-aware embedding layer
        self.node_type_embedding = NodeTypeAwareEmbedding(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            node_type_embedding_dim=self.node_type_embedding_dim
        )
        
        # Learnable type embeddings [2, embedding_dim] for continuous/discrete
        self.type_embeddings = nn.Parameter(
            torch.randn(2, self.node_type_embedding_dim)
        )
        
        # Positional encoding for feature dimensions
        self.register_buffer('pos_encoding', self._create_positional_encoding())
        
        # Final projection layer
        self.output_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Initialize parameters
        self._initialize_parameters()
        
    def _create_positional_encoding(self) -> torch.Tensor:
        """
        Create sinusoidal positional encoding for feature dimensions.
        
        Returns:
            Positional encoding tensor [input_dim, hidden_dim]
        """
        pe = torch.zeros(self.input_dim, self.hidden_dim)
        position = torch.arange(0, self.input_dim, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, self.hidden_dim, 2).float() *
                           -(math.log(10000.0) / self.hidden_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if self.hidden_dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
            
        return pe
        
    def _initialize_parameters(self):
        """Initialize model parameters with appropriate schemes."""
        # Initialize type embeddings with small random values
        nn.init.normal_(self.type_embeddings, mean=0.0, std=0.1)
        
        # Initialize linear layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                x: torch.Tensor,
                node_type_mask: torch.Tensor) -> torch.Tensor:
        """
        Encode heterogeneous node features with type-aware processing.
        
        Args:
            x: Input node features [B, T, N, F]
            node_type_mask: Node type mask [N, 2] where [:, 0] indicates 
                          continuous nodes and [:, 1] indicates discrete nodes
                          
        Returns:
            Encoded features [B, T, N, D] with type information preserved
        """
        # Validate inputs
        self._validate_inputs(x, node_type_mask)
        
        B, T, N, F = x.shape
        
        # Apply node type-aware encoding
        encoded = self.node_type_embedding(x, node_type_mask, self.type_embeddings)
        
        # Add positional encoding (broadcast across batch and time)
        # pos_encoding: [F, D] -> [1, 1, F, D] -> [B, T, F, D]
        if F <= self.pos_encoding.shape[0]:
            pos_enc = self.pos_encoding[:F].unsqueeze(0).unsqueeze(0)
            pos_enc = pos_enc.expand(B, T, -1, -1)
            
            # Add positional encoding to each node's features
            # We need to average or sum across feature dimension for each node
            # For now, we'll use mean pooling across features
            pos_contribution = pos_enc.mean(dim=2, keepdim=True).expand(-1, -1, N, -1)
            encoded = encoded + pos_contribution
        
        # Apply final projection
        encoded = self.output_projection(encoded)
        
        return encoded
        
    def _validate_inputs(self, x: torch.Tensor, node_type_mask: torch.Tensor):
        """Validate input tensors."""
        if len(x.shape) != 4:
            raise ValueError(f"Expected 4D input tensor [B, T, N, F], got {x.shape}")
            
        B, T, N, F = x.shape
        
        if F != self.input_dim:
            raise ValueError(f"Input feature dim {F} != expected {self.input_dim}")
            
        if node_type_mask.shape != (N, 2):
            raise ValueError(f"Expected node_type_mask shape ({N}, 2), got {node_type_mask.shape}")
            
        # Check that each node has exactly one type
        type_sums = node_type_mask.sum(dim=1)
        if not torch.allclose(type_sums, torch.ones_like(type_sums)):
            raise ValueError("Each node must have exactly one type (sum of mask should be 1)")
            
    def get_output_dim(self) -> int:
        """Get the output dimension of encoded features."""
        return self.hidden_dim
        
    def get_node_type_embeddings(self) -> torch.Tensor:
        """Get the learned node type embeddings."""
        return self.type_embeddings.clone()
        
    def set_node_type_registry(self, registry: NodeTypeRegistry):
        """
        Set the node type registry for this encoder.
        
        Args:
            registry: NodeTypeRegistry containing node type information
        """
        self.node_type_registry = registry
        
    def encode_with_registry(self, 
                           x: torch.Tensor,
                           registry: NodeTypeRegistry) -> torch.Tensor:
        """
        Convenience method to encode using a NodeTypeRegistry.
        
        Args:
            x: Input features [B, T, N, F]
            registry: NodeTypeRegistry with node type information
            
        Returns:
            Encoded features [B, T, N, D]
        """
        device = x.device
        node_type_mask = registry.get_type_mask(device)
        return self.forward(x, node_type_mask)