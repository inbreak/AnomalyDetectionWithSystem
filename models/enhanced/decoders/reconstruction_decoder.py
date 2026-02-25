"""
Enhanced Reconstruction Decoder for THeGraL-AD Model.

This module implements the paper-compliant reconstruction decoder with:
- Correct recovery of original feature dimensions
- Temporal consistency maintenance mechanisms
- Multi-scale reconstruction capabilities
- Proper dimension handling for [B, T, N, F] output

Requirements: FR-4.1, 3.3.1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List
import math

from ...core.base_classes import BaseDecoder
from ...core.data_structures import ModelConfig


class EnhancedReconstructionDecoder(BaseDecoder):
    """
    Enhanced reconstruction decoder implementing paper specifications.
    
    This decoder provides:
    1. Accurate recovery of original input feature dimensions
    2. Temporal consistency maintenance across time steps
    3. Multi-scale reconstruction for different feature types
    4. Proper handling of heterogeneous node features
    5. Attention-based feature reconstruction
    
    The decoder takes encoded features from NCDE processing and reconstructs
    the original input features while maintaining temporal relationships.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the enhanced reconstruction decoder.
        
        Args:
            config: Model configuration containing decoder parameters
        """
        super().__init__(config)
        
        self.hidden_dim = config.hidden_dim
        self.output_dim = config.input_dim  # Reconstruct to original input dimension
        self.num_layers = getattr(config, 'decoder_layers', 2)
        self.dropout_rate = getattr(config, 'decoder_dropout', 0.1)
        
        # Multi-scale reconstruction components
        self.multi_scale_decoder = MultiScaleReconstructionModule(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            num_scales=3,
            dropout_rate=self.dropout_rate
        )
        
        # Temporal consistency module
        self.temporal_consistency = TemporalConsistencyModule(
            feature_dim=self.output_dim,
            hidden_dim=self.hidden_dim // 2,
            consistency_weight=getattr(config, 'temporal_consistency_weight', 0.1)
        )
        
        # Attention-based feature reconstruction
        self.feature_attention = FeatureReconstructionAttention(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            num_heads=max(1, self.hidden_dim // 64)
        )
        
        # Heterogeneous feature reconstruction
        self.heterogeneous_reconstructor = HeterogeneousFeatureReconstructor(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            continuous_dim=getattr(config, 'continuous_dim', 64),
            discrete_dim=getattr(config, 'discrete_dim', 32)
        )
        
        # Final output projection with residual connection
        self.output_projection = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
            nn.Dropout(self.dropout_rate)
        )
        
        # Learnable reconstruction weights for different components
        self.reconstruction_weights = nn.Parameter(torch.ones(4) / 4)  # 4 components
        
        # Initialize weights
        self._initialize_weights()
        
    def get_output_dim(self) -> int:
        """Get the output dimension."""
        return self.output_dim
        
    def _initialize_weights(self):
        """Initialize decoder weights for stable reconstruction."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Use smaller initialization for reconstruction stability
                nn.init.xavier_normal_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                encoded_features: torch.Tensor,
                original_features: Optional[torch.Tensor] = None,
                node_type_mask: Optional[torch.Tensor] = None,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Reconstruct original features from encoded representations.
        
        Args:
            encoded_features: Encoded features from NCDE [B, T, N, hidden_dim]
            original_features: Original input features for residual connections [B, T, N, F]
            node_type_mask: Node type mask for heterogeneous processing [N, num_types]
            timestamps: Timestamps for temporal consistency [B, T]
            
        Returns:
            Reconstructed features [B, T, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Validate input dimensions
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim {self.hidden_dim}, got {D}")
            
        # Component 1: Multi-scale reconstruction
        multi_scale_output = self.multi_scale_decoder(encoded_features)
        
        # Component 2: Attention-based reconstruction
        attention_output = self.feature_attention(encoded_features)
        
        # Component 3: Heterogeneous feature reconstruction
        if node_type_mask is not None:
            heterogeneous_output = self.heterogeneous_reconstructor(
                encoded_features, node_type_mask
            )
        else:
            # Use standard reconstruction if no type information
            heterogeneous_output = multi_scale_output
            
        # Component 4: Temporal consistency enhancement
        if timestamps is not None and T > 1:
            temporal_output = self.temporal_consistency(
                multi_scale_output, timestamps
            )
        else:
            temporal_output = multi_scale_output
            
        # Combine all reconstruction components with learnable weights
        weights = F.softmax(self.reconstruction_weights, dim=0)
        
        combined_output = (
            weights[0] * multi_scale_output +
            weights[1] * attention_output +
            weights[2] * heterogeneous_output +
            weights[3] * temporal_output
        )
        
        # Apply final output projection
        reconstructed = self.output_projection(combined_output)
        
        # Add residual connection if original features provided
        if original_features is not None:
            # Ensure dimensions match
            if original_features.shape[-1] == reconstructed.shape[-1]:
                reconstructed = reconstructed + 0.1 * original_features
                
        # Ensure output has correct dimensions
        assert reconstructed.shape == (B, T, N, self.output_dim), \
            f"Output shape {reconstructed.shape} != expected {(B, T, N, self.output_dim)}"
            
        return reconstructed
        
    def get_reconstruction_loss(self,
                              reconstructed: torch.Tensor,
                              original: torch.Tensor,
                              reduction: str = 'mean') -> torch.Tensor:
        """
        Compute reconstruction loss with temporal consistency.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            original: Original features [B, T, N, F]
            reduction: Loss reduction method ('mean', 'sum', 'none')
            
        Returns:
            Reconstruction loss scalar or tensor
        """
        # Basic reconstruction loss (MSE)
        recon_loss = F.mse_loss(reconstructed, original, reduction='none')
        
        # Add temporal consistency loss if multiple time steps
        if original.shape[1] > 1:
            temporal_loss = self.temporal_consistency.compute_consistency_loss(
                reconstructed, original
            )
            # Weight temporal loss
            total_loss = recon_loss + 0.1 * temporal_loss.unsqueeze(-1)
        else:
            total_loss = recon_loss
            
        # Apply reduction
        if reduction == 'mean':
            return total_loss.mean()
        elif reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss
            
    def get_reconstruction_statistics(self,
                                    reconstructed: torch.Tensor,
                                    original: torch.Tensor) -> Dict:
        """
        Get reconstruction quality statistics.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            original: Original features [B, T, N, F]
            
        Returns:
            Dictionary with reconstruction statistics
        """
        with torch.no_grad():
            # Basic reconstruction metrics
            mse = F.mse_loss(reconstructed, original)
            mae = F.l1_loss(reconstructed, original)
            
            # Correlation coefficient
            recon_flat = reconstructed.reshape(-1)
            orig_flat = original.reshape(-1)
            correlation = torch.corrcoef(torch.stack([recon_flat, orig_flat]))[0, 1]
            
            # Component weights
            weights = F.softmax(self.reconstruction_weights, dim=0)
            
            # Temporal consistency if applicable
            temporal_consistency = 0.0
            if original.shape[1] > 1:
                temporal_consistency = self.temporal_consistency.compute_consistency_loss(
                    reconstructed, original
                ).item()
                
            return {
                'mse_loss': mse.item(),
                'mae_loss': mae.item(),
                'correlation': correlation.item() if not torch.isnan(correlation) else 0.0,
                'temporal_consistency_loss': temporal_consistency,
                'component_weights': {
                    'multi_scale': weights[0].item(),
                    'attention': weights[1].item(),
                    'heterogeneous': weights[2].item(),
                    'temporal': weights[3].item()
                }
            }


class MultiScaleReconstructionModule(nn.Module):
    """
    Multi-scale reconstruction module for handling different feature scales.
    
    This module reconstructs features at multiple scales and combines them
    to handle both fine-grained and coarse-grained feature patterns.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 num_scales: int = 3,
                 dropout_rate: float = 0.1):
        """
        Initialize multi-scale reconstruction.
        
        Args:
            hidden_dim: Hidden dimension from encoder
            output_dim: Output feature dimension
            num_scales: Number of reconstruction scales
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.num_scales = num_scales
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Create reconstruction networks for each scale
        self.scale_networks = nn.ModuleList()
        
        for scale in range(num_scales):
            # Different network architectures for different scales
            if scale == 0:  # Fine-grained scale
                network = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                    nn.Linear(hidden_dim, output_dim)
                )
            elif scale == 1:  # Medium scale
                network = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                    nn.Linear(hidden_dim // 2, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, output_dim)
                )
            else:  # Coarse-grained scale
                network = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 4),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                    nn.Linear(hidden_dim // 4, output_dim)
                )
                
            self.scale_networks.append(network)
            
        # Scale fusion network
        self.scale_fusion = nn.Sequential(
            nn.Linear(output_dim * num_scales, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
        
        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-scale reconstruction.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            
        Returns:
            Multi-scale reconstructed features [B, T, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Flatten for processing
        flat_features = encoded_features.view(-1, D)  # [B*T*N, D]
        
        # Apply each scale network
        scale_outputs = []
        for scale_net in self.scale_networks:
            scale_output = scale_net(flat_features)  # [B*T*N, output_dim]
            scale_outputs.append(scale_output)
            
        # Combine scales with learned weights
        weights = F.softmax(self.scale_weights, dim=0)
        weighted_output = sum(w * output for w, output in zip(weights, scale_outputs))
        
        # Alternative: Concatenate and fuse
        concatenated = torch.cat(scale_outputs, dim=-1)  # [B*T*N, output_dim * num_scales]
        fused_output = self.scale_fusion(concatenated)   # [B*T*N, output_dim]
        
        # Combine weighted and fused outputs
        final_output = 0.7 * weighted_output + 0.3 * fused_output
        
        # Reshape back to original dimensions
        return final_output.view(B, T, N, self.output_dim)


class TemporalConsistencyModule(nn.Module):
    """
    Temporal consistency module for maintaining smooth temporal transitions.
    
    This module ensures that reconstructed features maintain temporal
    consistency across time steps, reducing temporal artifacts.
    """
    
    def __init__(self, 
                 feature_dim: int,
                 hidden_dim: int,
                 consistency_weight: float = 0.1):
        """
        Initialize temporal consistency module.
        
        Args:
            feature_dim: Feature dimension
            hidden_dim: Hidden dimension for processing
            consistency_weight: Weight for consistency loss
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.consistency_weight = consistency_weight
        
        # Temporal smoothing network
        self.temporal_smoother = nn.Sequential(
            nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, feature_dim, kernel_size=3, padding=1)
        )
        
        # Temporal attention for consistency
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=max(1, feature_dim // 64),
            batch_first=True
        )
        
    def forward(self, 
                features: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply temporal consistency enhancement.
        
        Args:
            features: Input features [B, T, N, F]
            timestamps: Optional timestamps [B, T]
            
        Returns:
            Temporally consistent features [B, T, N, F]
        """
        B, T, N, F = features.shape
        
        if T <= 1:
            return features
            
        # Process each node separately for temporal consistency
        consistent_features = torch.zeros_like(features)
        
        for n in range(N):
            node_features = features[:, :, n, :]  # [B, T, F]
            
            # Apply temporal smoothing using 1D convolution
            # Reshape for conv1d: [B, F, T]
            node_features_conv = node_features.transpose(1, 2)
            smoothed = self.temporal_smoother(node_features_conv)
            smoothed = smoothed.transpose(1, 2)  # [B, T, F]
            
            # Apply temporal attention
            attended, _ = self.temporal_attention(
                smoothed, smoothed, smoothed
            )
            
            consistent_features[:, :, n, :] = attended
            
        return consistent_features
        
    def compute_consistency_loss(self,
                               reconstructed: torch.Tensor,
                               original: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal consistency loss.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            original: Original features [B, T, N, F]
            
        Returns:
            Consistency loss scalar
        """
        if reconstructed.shape[1] <= 1:
            return torch.tensor(0.0, device=reconstructed.device)
            
        # Compute temporal differences
        recon_diff = reconstructed[:, 1:] - reconstructed[:, :-1]  # [B, T-1, N, F]
        orig_diff = original[:, 1:] - original[:, :-1]            # [B, T-1, N, F]
        
        # Consistency loss: differences should be similar
        consistency_loss = F.mse_loss(recon_diff, orig_diff)
        
        return consistency_loss * self.consistency_weight


class FeatureReconstructionAttention(nn.Module):
    """
    Attention-based feature reconstruction module.
    
    This module uses attention mechanisms to selectively reconstruct
    different feature components based on their importance.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 num_heads: int = 8):
        """
        Initialize feature reconstruction attention.
        
        Args:
            hidden_dim: Hidden dimension from encoder
            output_dim: Output feature dimension
            num_heads: Number of attention heads
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        
        # Multi-head attention for feature reconstruction
        self.feature_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Feature importance network
        self.importance_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid()
        )
        
        # Reconstruction projection
        self.reconstruction_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Apply attention-based feature reconstruction.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            
        Returns:
            Attention-reconstructed features [B, T, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Reshape for attention: [B*N, T, D]
        reshaped_features = encoded_features.transpose(1, 2).contiguous().view(B * N, T, D)
        
        # Apply self-attention across time dimension
        attended_features, attention_weights = self.feature_attention(
            reshaped_features, reshaped_features, reshaped_features
        )
        
        # Reshape back: [B, T, N, D]
        attended_features = attended_features.view(B, N, T, D).transpose(1, 2)
        
        # Compute feature importance
        importance_scores = self.importance_network(attended_features)  # [B, T, N, output_dim]
        
        # Apply reconstruction projection
        reconstructed = self.reconstruction_projection(attended_features)  # [B, T, N, output_dim]
        
        # Apply importance weighting
        weighted_reconstruction = reconstructed * importance_scores
        
        return weighted_reconstruction


class HeterogeneousFeatureReconstructor(nn.Module):
    """
    Heterogeneous feature reconstruction for different node types.
    
    This module handles reconstruction of continuous and discrete features
    using type-specific reconstruction strategies.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 continuous_dim: int = 64,
                 discrete_dim: int = 32):
        """
        Initialize heterogeneous feature reconstructor.
        
        Args:
            hidden_dim: Hidden dimension from encoder
            output_dim: Output feature dimension
            continuous_dim: Dimension for continuous feature processing
            discrete_dim: Dimension for discrete feature processing
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.continuous_dim = continuous_dim
        self.discrete_dim = discrete_dim
        
        # Continuous feature reconstruction
        self.continuous_reconstructor = nn.Sequential(
            nn.Linear(hidden_dim, continuous_dim),
            nn.ReLU(),
            nn.Linear(continuous_dim, output_dim),
            nn.Tanh()  # Bounded output for continuous features
        )
        
        # Discrete feature reconstruction
        self.discrete_reconstructor = nn.Sequential(
            nn.Linear(hidden_dim, discrete_dim),
            nn.ReLU(),
            nn.Linear(discrete_dim, output_dim),
            nn.Sigmoid()  # Probability-like output for discrete features
        )
        
        # Type-specific fusion
        self.type_fusion = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, 
                encoded_features: torch.Tensor,
                node_type_mask: torch.Tensor) -> torch.Tensor:
        """
        Apply heterogeneous feature reconstruction.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            node_type_mask: Node type mask [N, 2] (continuous, discrete)
            
        Returns:
            Heterogeneous reconstructed features [B, T, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Flatten for processing
        flat_features = encoded_features.view(-1, D)  # [B*T*N, D]
        
        # Apply type-specific reconstruction
        continuous_recon = self.continuous_reconstructor(flat_features)  # [B*T*N, output_dim]
        discrete_recon = self.discrete_reconstructor(flat_features)      # [B*T*N, output_dim]
        
        # Expand node type mask for all batches and time steps
        expanded_mask = node_type_mask.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)  # [B, T, N, 2]
        flat_mask = expanded_mask.reshape(-1, 2)  # [B*T*N, 2]
        
        # Weight reconstructions by node type
        continuous_weight = flat_mask[:, 0:1]  # [B*T*N, 1]
        discrete_weight = flat_mask[:, 1:2]    # [B*T*N, 1]
        
        # Combine reconstructions
        weighted_recon = (continuous_weight * continuous_recon + 
                         discrete_weight * discrete_recon)
        
        # Alternative: Concatenate and fuse
        concatenated = torch.cat([continuous_recon, discrete_recon], dim=-1)
        fused_recon = self.type_fusion(concatenated)
        
        # Final combination
        final_recon = 0.7 * weighted_recon + 0.3 * fused_recon
        
        # Reshape back to original dimensions
        return final_recon.view(B, T, N, self.output_dim)