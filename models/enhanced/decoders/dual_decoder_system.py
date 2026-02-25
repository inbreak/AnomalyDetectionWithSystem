"""
Enhanced Dual Decoder System for THeGraL-AD Model.

This module implements the complete dual decoder system combining
reconstruction and prediction decoders according to paper specifications.

Requirements: FR-4.1, 3.3.1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List, Union
import warnings

from ...core.base_classes import BaseDecoder
from ...core.data_structures import ModelConfig, THEGData
from .reconstruction_decoder import EnhancedReconstructionDecoder
from .prediction_decoder import EnhancedPredictionDecoder


class DualDecoderSystem(BaseDecoder):
    """
    Enhanced dual decoder system implementing paper specifications.
    
    This system provides:
    1. Separate reconstruction and prediction decoders
    2. Proper output dimension handling for both decoders
    3. Coordinated training and inference
    4. Comprehensive loss computation
    5. Performance monitoring and statistics
    
    The system takes encoded features from NCDE processing and produces
    both reconstructed features and next-step predictions.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the dual decoder system.
        
        Args:
            config: Model configuration containing decoder parameters
        """
        super().__init__(config)
        
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.output_dim = config.input_dim
        
        # Initialize reconstruction decoder
        self.reconstruction_decoder = EnhancedReconstructionDecoder(config)
        
        # Initialize prediction decoder
        self.prediction_decoder = EnhancedPredictionDecoder(config)
        
        # Decoder coordination module
        self.decoder_coordinator = DecoderCoordinator(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            coordination_strategy=getattr(config, 'decoder_coordination', 'independent')
        )
        
        # Loss computation weights
        self.reconstruction_weight = getattr(config, 'reconstruction_weight', 0.7)
        self.prediction_weight = getattr(config, 'prediction_weight', 0.3)
        self.coordination_weight = getattr(config, 'coordination_weight', 0.1)
        
        # Performance monitoring
        self.performance_monitor = DecoderPerformanceMonitor()
        
        # Adaptive loss weighting
        self.adaptive_loss_weighting = AdaptiveLossWeighting(
            initial_recon_weight=self.reconstruction_weight,
            initial_pred_weight=self.prediction_weight
        )
        
    def get_output_dim(self) -> int:
        """Get the output dimension."""
        return self.output_dim
        
    def forward(self, 
                encoded_features: torch.Tensor,
                original_features: Optional[torch.Tensor] = None,
                node_type_mask: Optional[torch.Tensor] = None,
                timestamps: Optional[torch.Tensor] = None,
                edge_index: Optional[torch.Tensor] = None,
                edge_attr: Optional[torch.Tensor] = None,
                return_intermediate: bool = False) -> Union[Tuple[torch.Tensor, torch.Tensor], Dict]:
        """
        Apply dual decoder system to encoded features.
        
        Args:
            encoded_features: Encoded features from NCDE [B, T, N, hidden_dim]
            original_features: Original input features [B, T, N, F] (optional)
            node_type_mask: Node type mask [N, num_types] (optional)
            timestamps: Timestamps [B, T] (optional)
            edge_index: Edge connectivity [2, E] (optional)
            edge_attr: Edge attributes [E, edge_dim] (optional)
            return_intermediate: Whether to return intermediate results
            
        Returns:
            If return_intermediate=False: Tuple of (reconstructed [B, T, N, F], predicted [B, 1, N, F])
            If return_intermediate=True: Dictionary with all intermediate results
        """
        B, T, N, D = encoded_features.shape
        
        # Validate input dimensions
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim {self.hidden_dim}, got {D}")
            
        # Apply decoder coordination if enabled
        coordinated_features = self.decoder_coordinator(
            encoded_features, original_features, timestamps
        )
        
        # Reconstruction decoder
        try:
            reconstructed = self.reconstruction_decoder(
                coordinated_features,
                original_features=original_features,
                node_type_mask=node_type_mask,
                timestamps=timestamps
            )
        except Exception as e:
            warnings.warn(f"Reconstruction decoder failed: {e}, using fallback")
            reconstructed = self._fallback_reconstruction(encoded_features)
            
        # Prediction decoder
        try:
            predicted = self.prediction_decoder(
                coordinated_features,
                timestamps=timestamps,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_prediction_steps=1
            )
        except Exception as e:
            warnings.warn(f"Prediction decoder failed: {e}, using fallback")
            predicted = self._fallback_prediction(encoded_features)
            
        # Validate output dimensions
        expected_recon_shape = (B, T, N, self.output_dim)
        expected_pred_shape = (B, 1, N, self.output_dim)
        
        if reconstructed.shape != expected_recon_shape:
            raise RuntimeError(f"Reconstruction output shape {reconstructed.shape} != expected {expected_recon_shape}")
        if predicted.shape != expected_pred_shape:
            raise RuntimeError(f"Prediction output shape {predicted.shape} != expected {expected_pred_shape}")
            
        # Update performance monitoring
        self.performance_monitor.update(reconstructed, predicted, original_features)
        
        if return_intermediate:
            return {
                'reconstructed': reconstructed,
                'predicted': predicted,
                'coordinated_features': coordinated_features,
                'reconstruction_stats': self.reconstruction_decoder.get_reconstruction_statistics(
                    reconstructed, original_features
                ) if original_features is not None else {},
                'prediction_stats': self.prediction_decoder.get_prediction_statistics(
                    predicted, original_features[:, -1:] if original_features is not None else predicted
                ),
                'performance_stats': self.performance_monitor.get_statistics()
            }
        else:
            return reconstructed, predicted
            
    def compute_dual_loss(self,
                         reconstructed: torch.Tensor,
                         predicted: torch.Tensor,
                         original_features: torch.Tensor,
                         next_features: Optional[torch.Tensor] = None,
                         adaptive_weighting: bool = True) -> Dict[str, torch.Tensor]:
        """
        Compute comprehensive dual decoder loss.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            original_features: Original input features [B, T, N, F]
            next_features: Next time step features [B, 1, N, F] (optional)
            adaptive_weighting: Whether to use adaptive loss weighting
            
        Returns:
            Dictionary containing all loss components
        """
        # Reconstruction loss
        recon_loss = self.reconstruction_decoder.get_reconstruction_loss(
            reconstructed, original_features, reduction='mean'
        )
        
        # Prediction loss
        if next_features is not None:
            pred_loss = self.prediction_decoder.get_prediction_loss(
                predicted, next_features, reduction='mean'
            )
        else:
            # Use last time step as target if no next features provided
            pred_target = original_features[:, -1:, :, :]  # [B, 1, N, F]
            pred_loss = self.prediction_decoder.get_prediction_loss(
                predicted, pred_target, reduction='mean'
            )
            
        # Coordination loss (consistency between decoders)
        coordination_loss = self._compute_coordination_loss(
            reconstructed, predicted, original_features
        )
        
        # Get adaptive weights if enabled
        if adaptive_weighting:
            weights = self.adaptive_loss_weighting.get_weights(
                recon_loss.item(), pred_loss.item()
            )
            recon_weight = weights['reconstruction']
            pred_weight = weights['prediction']
        else:
            recon_weight = self.reconstruction_weight
            pred_weight = self.prediction_weight
            
        # Total loss
        total_loss = (
            recon_weight * recon_loss +
            pred_weight * pred_loss +
            self.coordination_weight * coordination_loss
        )
        
        return {
            'total_loss': total_loss,
            'reconstruction_loss': recon_loss,
            'prediction_loss': pred_loss,
            'coordination_loss': coordination_loss,
            'reconstruction_weight': torch.tensor(recon_weight),
            'prediction_weight': torch.tensor(pred_weight),
            'coordination_weight': torch.tensor(self.coordination_weight)
        }
        
    def _compute_coordination_loss(self,
                                 reconstructed: torch.Tensor,
                                 predicted: torch.Tensor,
                                 original_features: torch.Tensor) -> torch.Tensor:
        """
        Compute coordination loss between decoders.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            original_features: Original features [B, T, N, F]
            
        Returns:
            Coordination loss scalar
        """
        # Consistency loss: predicted should be consistent with reconstructed trend
        if reconstructed.shape[1] > 1:
            # Compute trend from reconstruction
            recon_last = reconstructed[:, -1:, :, :]  # [B, 1, N, F]
            recon_trend = recon_last - reconstructed[:, -2:-1, :, :]  # [B, 1, N, F]
            
            # Predicted should follow similar trend
            pred_trend = predicted - recon_last
            
            coordination_loss = F.mse_loss(pred_trend, recon_trend)
        else:
            # No temporal context for coordination
            coordination_loss = torch.tensor(0.0, device=reconstructed.device)
            
        return coordination_loss
        
    def _fallback_reconstruction(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Fallback reconstruction when main decoder fails.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            
        Returns:
            Fallback reconstructed features [B, T, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Simple linear projection as fallback
        if not hasattr(self, '_fallback_recon_proj'):
            self._fallback_recon_proj = nn.Linear(D, self.output_dim).to(encoded_features.device)
            
        flat_features = encoded_features.view(-1, D)
        fallback_recon = self._fallback_recon_proj(flat_features)
        
        return fallback_recon.view(B, T, N, self.output_dim)
        
    def _fallback_prediction(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Fallback prediction when main decoder fails.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            
        Returns:
            Fallback predicted features [B, 1, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Simple linear projection as fallback
        if not hasattr(self, '_fallback_pred_proj'):
            self._fallback_pred_proj = nn.Linear(D, self.output_dim).to(encoded_features.device)
            
        # Use last time step for prediction
        last_features = encoded_features[:, -1, :, :]  # [B, N, D]
        fallback_pred = self._fallback_pred_proj(last_features)
        
        return fallback_pred.unsqueeze(1)  # [B, 1, N, output_dim]
        
    def get_decoder_statistics(self) -> Dict:
        """
        Get comprehensive decoder statistics.
        
        Returns:
            Dictionary with decoder performance statistics
        """
        stats = {
            'performance_monitor': self.performance_monitor.get_statistics(),
            'adaptive_weights': self.adaptive_loss_weighting.get_current_weights(),
            'decoder_coordination': self.decoder_coordinator.get_statistics()
        }
        
        return stats
        
    def reset_statistics(self):
        """Reset all decoder statistics."""
        self.performance_monitor.reset()
        self.adaptive_loss_weighting.reset()
        self.decoder_coordinator.reset_statistics()


class DecoderCoordinator(nn.Module):
    """
    Decoder coordination module for coordinating reconstruction and prediction.
    
    This module ensures that the two decoders work together effectively
    by sharing information and maintaining consistency.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 coordination_strategy: str = 'independent'):
        """
        Initialize decoder coordinator.
        
        Args:
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            coordination_strategy: Coordination strategy ('independent', 'shared', 'attention')
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.coordination_strategy = coordination_strategy
        
        if coordination_strategy == 'shared':
            # Shared feature transformation
            self.shared_transform = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim)
            )
        elif coordination_strategy == 'attention':
            # Attention-based coordination
            self.coordination_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=max(1, hidden_dim // 64),
                batch_first=True
            )
            
        # Statistics tracking
        self.coordination_stats = {
            'coordination_calls': 0,
            'average_feature_norm': 0.0
        }
        
    def forward(self, 
                encoded_features: torch.Tensor,
                original_features: Optional[torch.Tensor] = None,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply decoder coordination.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            original_features: Original features [B, T, N, F] (optional)
            timestamps: Timestamps [B, T] (optional)
            
        Returns:
            Coordinated features [B, T, N, hidden_dim]
        """
        self.coordination_stats['coordination_calls'] += 1
        
        if self.coordination_strategy == 'independent':
            # No coordination, return as-is
            coordinated = encoded_features
            
        elif self.coordination_strategy == 'shared':
            # Apply shared transformation
            B, T, N, D = encoded_features.shape
            flat_features = encoded_features.view(-1, D)
            transformed = self.shared_transform(flat_features)
            coordinated = transformed.view(B, T, N, D)
            
        elif self.coordination_strategy == 'attention':
            # Apply attention-based coordination
            B, T, N, D = encoded_features.shape
            
            # Reshape for attention: [B*N, T, D]
            reshaped = encoded_features.transpose(1, 2).contiguous().view(B * N, T, D)
            
            # Apply self-attention
            attended, _ = self.coordination_attention(reshaped, reshaped, reshaped)
            
            # Reshape back: [B, T, N, D]
            coordinated = attended.view(B, N, T, D).transpose(1, 2)
            
        else:
            coordinated = encoded_features
            
        # Update statistics
        with torch.no_grad():
            current_norm = coordinated.norm().item()
            self.coordination_stats['average_feature_norm'] = (
                0.9 * self.coordination_stats['average_feature_norm'] + 
                0.1 * current_norm
            )
            
        return coordinated
        
    def get_statistics(self) -> Dict:
        """Get coordination statistics."""
        return self.coordination_stats.copy()
        
    def reset_statistics(self):
        """Reset coordination statistics."""
        self.coordination_stats = {
            'coordination_calls': 0,
            'average_feature_norm': 0.0
        }


class DecoderPerformanceMonitor:
    """
    Performance monitoring for dual decoder system.
    
    This class tracks various performance metrics for both decoders
    and provides insights into their behavior.
    """
    
    def __init__(self):
        """Initialize performance monitor."""
        self.reset()
        
    def update(self, 
               reconstructed: torch.Tensor,
               predicted: torch.Tensor,
               original: Optional[torch.Tensor] = None):
        """
        Update performance statistics.
        
        Args:
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            original: Original features [B, T, N, F] (optional)
        """
        self.update_count += 1
        
        with torch.no_grad():
            # Basic statistics
            recon_norm = reconstructed.norm().item()
            pred_norm = predicted.norm().item()
            
            self.reconstruction_norms.append(recon_norm)
            self.prediction_norms.append(pred_norm)
            
            # Quality metrics if original provided
            if original is not None:
                recon_mse = F.mse_loss(reconstructed, original).item()
                
                # Prediction quality (use last time step as target)
                pred_target = original[:, -1:, :, :]
                pred_mse = F.mse_loss(predicted, pred_target).item()
                
                self.reconstruction_errors.append(recon_mse)
                self.prediction_errors.append(pred_mse)
                
    def get_statistics(self) -> Dict:
        """Get performance statistics."""
        if self.update_count == 0:
            return {'update_count': 0}
            
        stats = {
            'update_count': self.update_count,
            'reconstruction_norm_mean': sum(self.reconstruction_norms) / len(self.reconstruction_norms),
            'prediction_norm_mean': sum(self.prediction_norms) / len(self.prediction_norms),
        }
        
        if self.reconstruction_errors:
            stats.update({
                'reconstruction_error_mean': sum(self.reconstruction_errors) / len(self.reconstruction_errors),
                'prediction_error_mean': sum(self.prediction_errors) / len(self.prediction_errors),
            })
            
        return stats
        
    def reset(self):
        """Reset all statistics."""
        self.update_count = 0
        self.reconstruction_norms = []
        self.prediction_norms = []
        self.reconstruction_errors = []
        self.prediction_errors = []


class AdaptiveLossWeighting:
    """
    Adaptive loss weighting for balancing reconstruction and prediction losses.
    
    This class dynamically adjusts the weights of reconstruction and prediction
    losses based on their relative magnitudes and training progress.
    """
    
    def __init__(self, 
                 initial_recon_weight: float = 0.7,
                 initial_pred_weight: float = 0.3,
                 adaptation_rate: float = 0.01):
        """
        Initialize adaptive loss weighting.
        
        Args:
            initial_recon_weight: Initial reconstruction weight
            initial_pred_weight: Initial prediction weight
            adaptation_rate: Rate of weight adaptation
        """
        self.initial_recon_weight = initial_recon_weight
        self.initial_pred_weight = initial_pred_weight
        self.adaptation_rate = adaptation_rate
        
        self.reset()
        
    def get_weights(self, recon_loss: float, pred_loss: float) -> Dict[str, float]:
        """
        Get adaptive weights based on current losses.
        
        Args:
            recon_loss: Current reconstruction loss
            pred_loss: Current prediction loss
            
        Returns:
            Dictionary with adaptive weights
        """
        # Update loss history
        self.recon_loss_history.append(recon_loss)
        self.pred_loss_history.append(pred_loss)
        
        # Keep only recent history
        if len(self.recon_loss_history) > 100:
            self.recon_loss_history.pop(0)
            self.pred_loss_history.pop(0)
            
        # Compute adaptive weights based on relative loss magnitudes
        if len(self.recon_loss_history) > 10:
            avg_recon = sum(self.recon_loss_history[-10:]) / 10
            avg_pred = sum(self.pred_loss_history[-10:]) / 10
            
            # Normalize weights based on relative magnitudes
            total_loss = avg_recon + avg_pred
            if total_loss > 0:
                # Inverse weighting: higher loss gets lower weight
                recon_weight = avg_pred / total_loss
                pred_weight = avg_recon / total_loss
                
                # Smooth adaptation
                self.current_recon_weight = (
                    (1 - self.adaptation_rate) * self.current_recon_weight +
                    self.adaptation_rate * recon_weight
                )
                self.current_pred_weight = (
                    (1 - self.adaptation_rate) * self.current_pred_weight +
                    self.adaptation_rate * pred_weight
                )
                
        return {
            'reconstruction': self.current_recon_weight,
            'prediction': self.current_pred_weight
        }
        
    def get_current_weights(self) -> Dict[str, float]:
        """Get current weights without updating."""
        return {
            'reconstruction': self.current_recon_weight,
            'prediction': self.current_pred_weight
        }
        
    def reset(self):
        """Reset adaptive weighting."""
        self.current_recon_weight = self.initial_recon_weight
        self.current_pred_weight = self.initial_pred_weight
        self.recon_loss_history = []
        self.pred_loss_history = []