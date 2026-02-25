"""
Node Type-Aware Encoder with Advanced Features.

This module provides additional node type-aware encoding capabilities
including dynamic type inference and adaptive encoding strategies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Union

from ..core.base_classes import BaseHeterogeneousEncoder
from ..core.data_structures import ModelConfig, NodeTypeRegistry, NodeType


class AdaptiveTypeInference(nn.Module):
    """
    Module for inferring node types from data when not explicitly provided.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Feature analysis network
        self.feature_analyzer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),  # continuous vs discrete
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Infer node types from input features.
        
        Args:
            x: Input features [B, T, N, F]
            
        Returns:
            Type probabilities [N, 2] (continuous, discrete)
        """
        B, T, N, F = x.shape
        
        # Compute statistics across batch and time dimensions
        # Mean and std for continuous type inference
        x_mean = x.mean(dim=(0, 1))  # [N, F]
        x_std = x.std(dim=(0, 1))    # [N, F]
        
        # Combine statistics
        x_stats = torch.cat([x_mean, x_std], dim=-1)  # [N, 2*F]
        
        # Pad or truncate to match input_dim
        if x_stats.shape[-1] > self.input_dim:
            x_stats = x_stats[:, :self.input_dim]
        elif x_stats.shape[-1] < self.input_dim:
            padding = torch.zeros(N, self.input_dim - x_stats.shape[-1], 
                                device=x.device, dtype=x.dtype)
            x_stats = torch.cat([x_stats, padding], dim=-1)
            
        # Infer types
        type_probs = self.feature_analyzer(x_stats)
        
        return type_probs


class NodeTypeAwareEncoder(BaseHeterogeneousEncoder):
    """
    Advanced node type-aware encoder with dynamic type inference and
    adaptive encoding strategies.
    
    This encoder can work with or without explicit node type information,
    and provides additional features for handling complex heterogeneous data.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        self.node_type_embedding_dim = config.node_type_embedding_dim
        
        # Adaptive type inference (optional)
        self.type_inference = AdaptiveTypeInference(
            input_dim=self.input_dim * 2,  # mean + std
            hidden_dim=self.hidden_dim // 2
        )
        
        # Separate encoders for each node type
        self.continuous_encoder = self._build_continuous_encoder()
        self.discrete_encoder = self._build_discrete_encoder()
        
        # Type-specific attention mechanisms
        self.continuous_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=config.num_heads // 2,
            dropout=config.attention_dropout,
            batch_first=True
        )
        
        self.discrete_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=config.num_heads // 2,
            dropout=config.attention_dropout,
            batch_first=True
        )
        
        # Cross-type interaction layer
        self.cross_type_interaction = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Type embeddings
        self.type_embeddings = nn.Parameter(
            torch.randn(2, self.node_type_embedding_dim)
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(self.hidden_dim + self.node_type_embedding_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self._initialize_parameters()
        
    def _build_continuous_encoder(self) -> nn.Module:
        """Build encoder for continuous features."""
        return nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU()
        )
        
    def _build_discrete_encoder(self) -> nn.Module:
        """Build encoder for discrete features."""
        return nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),  # Different activation for discrete
            nn.Dropout(0.15),  # Slightly higher dropout
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU()
        )
        
    def _initialize_parameters(self):
        """Initialize model parameters."""
        nn.init.normal_(self.type_embeddings, mean=0.0, std=0.1)
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                x: torch.Tensor,
                node_type_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode heterogeneous node features with advanced type-aware processing.
        
        Args:
            x: Input node features [B, T, N, F]
            node_type_mask: Optional node type mask [N, 2]. If None, will be inferred.
                          
        Returns:
            Encoded features [B, T, N, D]
        """
        B, T, N, F = x.shape
        
        # Infer node types if not provided
        if node_type_mask is None:
            type_probs = self.type_inference(x)
            # Convert probabilities to hard assignments
            node_type_mask = torch.nn.functional.gumbel_softmax(type_probs, tau=1.0, hard=True)
        
        # Validate node type mask
        self._validate_node_type_mask(node_type_mask, N)
        
        # Reshape for processing
        x_flat = x.view(B * T, N, F)  # [B*T, N, F]
        
        # Process through type-specific encoders
        continuous_encoded = self._encode_continuous_nodes(x_flat, node_type_mask)
        discrete_encoded = self._encode_discrete_nodes(x_flat, node_type_mask)
        
        # Apply type-specific attention
        continuous_attended = self._apply_continuous_attention(continuous_encoded)
        discrete_attended = self._apply_discrete_attention(discrete_encoded)
        
        # Cross-type interaction
        combined_features = self._cross_type_interaction(
            continuous_attended, discrete_attended, node_type_mask
        )
        
        # Add type embeddings
        type_embedded = self._add_type_embeddings(combined_features, node_type_mask)
        
        # Final projection
        output = self.output_projection(type_embedded)
        
        # Reshape back to original dimensions
        output = output.view(B, T, N, self.hidden_dim)
        
        return output
        
    def _encode_continuous_nodes(self, 
                               x: torch.Tensor, 
                               node_type_mask: torch.Tensor) -> torch.Tensor:
        """Encode continuous nodes."""
        BT, N, F = x.shape
        
        # Apply continuous encoder to all nodes
        encoded = self.continuous_encoder(x.view(-1, F)).view(BT, N, -1)
        
        # Mask out non-continuous nodes
        continuous_mask = node_type_mask[:, 0].unsqueeze(0).unsqueeze(-1)  # [1, N, 1]
        encoded = encoded * continuous_mask
        
        return encoded
        
    def _encode_discrete_nodes(self, 
                             x: torch.Tensor, 
                             node_type_mask: torch.Tensor) -> torch.Tensor:
        """Encode discrete nodes."""
        BT, N, F = x.shape
        
        # Apply discrete encoder to all nodes
        encoded = self.discrete_encoder(x.view(-1, F)).view(BT, N, -1)
        
        # Mask out non-discrete nodes
        discrete_mask = node_type_mask[:, 1].unsqueeze(0).unsqueeze(-1)  # [1, N, 1]
        encoded = encoded * discrete_mask
        
        return encoded
        
    def _apply_continuous_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention mechanism for continuous nodes."""
        # x: [BT, N, D]
        attended, _ = self.continuous_attention(x, x, x)
        return attended
        
    def _apply_discrete_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention mechanism for discrete nodes."""
        # x: [BT, N, D]
        attended, _ = self.discrete_attention(x, x, x)
        return attended
        
    def _cross_type_interaction(self, 
                              continuous: torch.Tensor,
                              discrete: torch.Tensor,
                              node_type_mask: torch.Tensor) -> torch.Tensor:
        """Enable interaction between continuous and discrete node representations."""
        # Combine both representations
        combined = torch.cat([continuous, discrete], dim=-1)  # [BT, N, 2*D]
        
        # Apply cross-type interaction
        interacted = self.cross_type_interaction(combined)  # [BT, N, D]
        
        # Weighted combination based on node types
        continuous_mask = node_type_mask[:, 0].unsqueeze(0).unsqueeze(-1)
        discrete_mask = node_type_mask[:, 1].unsqueeze(0).unsqueeze(-1)
        
        output = (continuous_mask * continuous + 
                 discrete_mask * discrete + 
                 0.1 * interacted)  # Small contribution from interaction
        
        return output
        
    def _add_type_embeddings(self, 
                           x: torch.Tensor, 
                           node_type_mask: torch.Tensor) -> torch.Tensor:
        """Add learned type embeddings to node representations."""
        BT, N, D = x.shape
        
        # Get type embeddings for each node
        continuous_mask = node_type_mask[:, 0]  # [N]
        discrete_mask = node_type_mask[:, 1]    # [N]
        
        # Weighted type embeddings: [N, embedding_dim]
        node_type_emb = (continuous_mask.unsqueeze(-1) * self.type_embeddings[0] + 
                        discrete_mask.unsqueeze(-1) * self.type_embeddings[1])
        
        # Expand for batch dimension: [BT, N, embedding_dim]
        node_type_emb = node_type_emb.unsqueeze(0).expand(BT, -1, -1)
        
        # Concatenate with node features
        combined = torch.cat([x, node_type_emb], dim=-1)
        
        return combined
        
    def _validate_node_type_mask(self, node_type_mask: torch.Tensor, N: int):
        """Validate node type mask."""
        if node_type_mask.shape != (N, 2):
            raise ValueError(f"Expected node_type_mask shape ({N}, 2), got {node_type_mask.shape}")
            
        # Check that probabilities are valid
        if not torch.all((node_type_mask >= 0) & (node_type_mask <= 1)):
            raise ValueError("Node type mask values must be in [0, 1]")
            
    def get_output_dim(self) -> int:
        """Get the output dimension of encoded features."""
        return self.hidden_dim
        
    def infer_node_types(self, x: torch.Tensor) -> torch.Tensor:
        """
        Infer node types from input data.
        
        Args:
            x: Input features [B, T, N, F]
            
        Returns:
            Inferred node type probabilities [N, 2]
        """
        return self.type_inference(x)
        
    def get_type_embeddings(self) -> torch.Tensor:
        """Get the learned type embeddings."""
        return self.type_embeddings.clone()