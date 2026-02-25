"""
Comprehensive Anomaly Scorer for THeGraL-AD Model.

This module implements the paper-compliant anomaly scoring system according to
formulas 15-16, including weighted reconstruction and prediction error computation,
temporal consistency regularization, and multi-scale anomaly detection.

Requirements: FR-4.2, 3.3.2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List, Union
import numpy as np
import warnings

from ...core.base_classes import BaseAnomalyScorer
from ...core.data_structures import ModelConfig


class ComprehensiveAnomalyScorer(BaseAnomalyScorer):
    """
    Comprehensive anomaly scorer implementing formulas 15-16 from the paper.
    
    This scorer provides:
    1. Weighted reconstruction and prediction error computation (Formula 15)
    2. Comprehensive anomaly scoring with proper weighting (Formula 16)
    3. Temporal consistency regularization
    4. Multi-scale anomaly detection support
    5. Adaptive weighting mechanisms
    
    The scorer integrates with the enhanced dual decoder system to compute
    accurate anomaly scores based on both reconstruction quality and prediction accuracy.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the comprehensive anomaly scorer.
        
        Args:
            config: Model configuration containing scorer parameters
        """
        super().__init__(config)
        
        self.config = config
        
        # Scoring weights (Formula 16)
        self.reconstruction_weight = getattr(config, 'reconstruction_weight', 0.7)
        self.prediction_weight = getattr(config, 'prediction_weight', 0.3)
        self.temporal_consistency_weight = getattr(config, 'temporal_consistency_weight', 0.1)
        
        # Multi-scale detection parameters
        self.enable_multiscale = getattr(config, 'enable_multiscale_anomaly', True)
        self.scale_factors = getattr(config, 'anomaly_scale_factors', [1, 2, 4])
        
        # Temporal consistency parameters
        self.temporal_window_size = getattr(config, 'temporal_window_size', 3)
        self.consistency_threshold = getattr(config, 'consistency_threshold', 0.1)
        
        # Adaptive weighting
        self.adaptive_weighting = getattr(config, 'adaptive_anomaly_weighting', True)
        self.weight_adaptation_rate = getattr(config, 'weight_adaptation_rate', 0.01)
        
        # Multi-scale processing modules
        if self.enable_multiscale:
            self.scale_processors = nn.ModuleList([
                ScaleProcessor(scale_factor=scale, hidden_dim=config.hidden_dim)
                for scale in self.scale_factors
            ])
            
            # Scale fusion network
            self.scale_fusion = nn.Sequential(
                nn.Linear(len(self.scale_factors), len(self.scale_factors)),
                nn.ReLU(),
                nn.Linear(len(self.scale_factors), 1),
                nn.Sigmoid()
            )
        
        # Temporal consistency analyzer
        self.temporal_analyzer = TemporalConsistencyAnalyzer(
            window_size=self.temporal_window_size,
            hidden_dim=config.hidden_dim
        )
        
        # Adaptive weight controller
        if self.adaptive_weighting:
            self.weight_controller = AdaptiveWeightController(
                initial_recon_weight=self.reconstruction_weight,
                initial_pred_weight=self.prediction_weight,
                adaptation_rate=self.weight_adaptation_rate
            )
        
        # Statistics tracking
        self.scoring_stats = {
            'total_scores_computed': 0,
            'average_reconstruction_error': 0.0,
            'average_prediction_error': 0.0,
            'average_temporal_consistency': 0.0,
            'multiscale_contributions': [0.0] * len(self.scale_factors) if self.enable_multiscale else []
        }
        
    def forward(self,
                original: torch.Tensor,
                reconstructed: torch.Tensor,
                predicted: torch.Tensor,
                next_actual: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None,
                node_type_mask: Optional[torch.Tensor] = None,
                return_components: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute comprehensive anomaly scores according to formulas 15-16.
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            next_actual: Actual next time step features [B, 1, N, F]
            timestamps: Timestamps [B, T] (optional)
            node_type_mask: Node type mask [N, num_types] (optional)
            return_components: Whether to return individual score components
            
        Returns:
            If return_components=False: Anomaly scores [B, T, N]
            If return_components=True: Dictionary with all score components
        """
        B, T, N, F = original.shape
        
        # Validate input dimensions
        self._validate_inputs(original, reconstructed, predicted, next_actual)
        
        # Compute reconstruction error (Formula 15 component 1)
        reconstruction_error = self.compute_reconstruction_error(original, reconstructed)
        
        # Compute prediction error (Formula 15 component 2)
        prediction_error = self.compute_prediction_error(predicted, next_actual)
        
        # Expand prediction error to match temporal dimension
        prediction_error_expanded = self._expand_prediction_error(
            prediction_error, T, original.device
        )
        
        # Compute temporal consistency regularization (Formula 15 component 3)
        temporal_consistency = self.compute_temporal_consistency(
            original, reconstructed, predicted, timestamps
        )
        
        # Multi-scale anomaly detection
        if self.enable_multiscale:
            multiscale_scores = self._compute_multiscale_scores(
                reconstruction_error, prediction_error_expanded, temporal_consistency
            )
        else:
            multiscale_scores = torch.zeros_like(reconstruction_error)
        
        # Get adaptive weights if enabled
        if self.adaptive_weighting:
            weights = self.weight_controller.get_weights(
                reconstruction_error.mean().item(),
                prediction_error.mean().item()
            )
            recon_weight = weights['reconstruction']
            pred_weight = weights['prediction']
        else:
            recon_weight = self.reconstruction_weight
            pred_weight = self.prediction_weight
        
        # Comprehensive anomaly score computation (Formula 16)
        anomaly_scores = (
            recon_weight * reconstruction_error +
            pred_weight * prediction_error_expanded +
            self.temporal_consistency_weight * temporal_consistency +
            multiscale_scores
        )
        
        # Update statistics
        self._update_statistics(
            reconstruction_error, prediction_error, temporal_consistency, multiscale_scores
        )
        
        if return_components:
            return {
                'anomaly_scores': anomaly_scores,
                'reconstruction_error': reconstruction_error,
                'prediction_error': prediction_error_expanded,
                'temporal_consistency': temporal_consistency,
                'multiscale_scores': multiscale_scores,
                'weights': {
                    'reconstruction': recon_weight,
                    'prediction': pred_weight,
                    'temporal_consistency': self.temporal_consistency_weight
                },
                'statistics': self.get_scoring_statistics()
            }
        else:
            return anomaly_scores
    
    def compute_reconstruction_error(self,
                                   original: torch.Tensor,
                                   reconstructed: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction error component (Formula 15 part 1).
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            
        Returns:
            Reconstruction error [B, T, N]
        """
        # Element-wise squared error
        squared_error = (original - reconstructed) ** 2
        
        # Aggregate across feature dimension
        reconstruction_error = squared_error.mean(dim=-1)  # [B, T, N]
        
        return reconstruction_error
    
    def compute_prediction_error(self,
                               predicted: torch.Tensor,
                               actual: torch.Tensor) -> torch.Tensor:
        """
        Compute prediction error component (Formula 15 part 2).
        
        Args:
            predicted: Predicted features [B, 1, N, F]
            actual: Actual features [B, 1, N, F]
            
        Returns:
            Prediction error [B, 1, N]
        """
        # Element-wise squared error
        squared_error = (predicted - actual) ** 2
        
        # Aggregate across feature dimension
        prediction_error = squared_error.mean(dim=-1)  # [B, 1, N]
        
        return prediction_error
    
    def compute_temporal_consistency(self,
                                   original: torch.Tensor,
                                   reconstructed: torch.Tensor,
                                   predicted: torch.Tensor,
                                   timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute temporal consistency regularization (Formula 15 part 3).
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            timestamps: Timestamps [B, T] (optional)
            
        Returns:
            Temporal consistency scores [B, T, N]
        """
        B, T, N, F = original.shape
        
        # Use temporal analyzer to compute consistency
        consistency_scores = self.temporal_analyzer(
            original, reconstructed, predicted, timestamps
        )
        
        return consistency_scores
    
    def _compute_multiscale_scores(self,
                                 reconstruction_error: torch.Tensor,
                                 prediction_error: torch.Tensor,
                                 temporal_consistency: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale anomaly scores.
        
        Args:
            reconstruction_error: Reconstruction error [B, T, N]
            prediction_error: Prediction error [B, T, N]
            temporal_consistency: Temporal consistency [B, T, N]
            
        Returns:
            Multi-scale anomaly scores [B, T, N]
        """
        scale_scores = []
        
        for i, processor in enumerate(self.scale_processors):
            # Process each error component at different scales
            scale_recon = processor(reconstruction_error)
            scale_pred = processor(prediction_error)
            scale_temp = processor(temporal_consistency)
            
            # Combine scale-specific scores
            scale_score = (scale_recon + scale_pred + scale_temp) / 3.0
            scale_scores.append(scale_score)
            
            # Update statistics
            self.scoring_stats['multiscale_contributions'][i] = (
                0.9 * self.scoring_stats['multiscale_contributions'][i] +
                0.1 * scale_score.mean().item()
            )
        
        # Stack and fuse scales
        stacked_scores = torch.stack(scale_scores, dim=-1)  # [B, T, N, num_scales]
        
        # Apply scale fusion network
        B, T, N, num_scales = stacked_scores.shape
        flat_scores = stacked_scores.view(-1, num_scales)
        fusion_weights = self.scale_fusion(flat_scores)  # [B*T*N, 1]
        
        # Weighted combination of scales
        fused_scores = (stacked_scores * fusion_weights.view(B, T, N, 1)).sum(dim=-1)
        
        return fused_scores
    
    def _expand_prediction_error(self,
                               prediction_error: torch.Tensor,
                               target_length: int,
                               device: torch.device) -> torch.Tensor:
        """
        Expand prediction error to match temporal dimension.
        
        Args:
            prediction_error: Prediction error [B, 1, N]
            target_length: Target temporal length T
            device: Device for tensor operations
            
        Returns:
            Expanded prediction error [B, T, N]
        """
        B, _, N = prediction_error.shape
        
        # Replicate the single prediction error across all time steps
        # This assumes the prediction error affects the entire sequence
        expanded_error = prediction_error.expand(B, target_length, N)
        
        # Alternative: Apply temporal decay to prediction error
        # decay_factors = torch.exp(-0.1 * torch.arange(target_length, device=device))
        # expanded_error = prediction_error * decay_factors.view(1, -1, 1)
        
        return expanded_error
    
    def _validate_inputs(self,
                        original: torch.Tensor,
                        reconstructed: torch.Tensor,
                        predicted: torch.Tensor,
                        next_actual: torch.Tensor):
        """
        Validate input tensor dimensions and properties.
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            next_actual: Actual next features [B, 1, N, F]
        """
        # Check dimension consistency
        if original.shape != reconstructed.shape:
            raise ValueError(f"Original and reconstructed shapes mismatch: {original.shape} vs {reconstructed.shape}")
        
        if predicted.shape != next_actual.shape:
            raise ValueError(f"Predicted and next_actual shapes mismatch: {predicted.shape} vs {next_actual.shape}")
        
        # Check temporal dimension consistency
        B, T, N, F = original.shape
        if predicted.shape[0] != B or predicted.shape[2] != N or predicted.shape[3] != F:
            raise ValueError(f"Prediction tensor dimensions incompatible with original: {predicted.shape} vs {original.shape}")
        
        # Check for NaN or infinite values
        for name, tensor in [('original', original), ('reconstructed', reconstructed), 
                           ('predicted', predicted), ('next_actual', next_actual)]:
            if torch.isnan(tensor).any():
                warnings.warn(f"NaN values detected in {name} tensor")
            if torch.isinf(tensor).any():
                warnings.warn(f"Infinite values detected in {name} tensor")
    
    def _update_statistics(self,
                          reconstruction_error: torch.Tensor,
                          prediction_error: torch.Tensor,
                          temporal_consistency: torch.Tensor,
                          multiscale_scores: torch.Tensor):
        """
        Update scoring statistics.
        
        Args:
            reconstruction_error: Reconstruction error tensor
            prediction_error: Prediction error tensor
            temporal_consistency: Temporal consistency tensor
            multiscale_scores: Multi-scale scores tensor
        """
        self.scoring_stats['total_scores_computed'] += 1
        
        # Update running averages
        alpha = 0.1  # Smoothing factor
        
        self.scoring_stats['average_reconstruction_error'] = (
            (1 - alpha) * self.scoring_stats['average_reconstruction_error'] +
            alpha * reconstruction_error.mean().item()
        )
        
        self.scoring_stats['average_prediction_error'] = (
            (1 - alpha) * self.scoring_stats['average_prediction_error'] +
            alpha * prediction_error.mean().item()
        )
        
        self.scoring_stats['average_temporal_consistency'] = (
            (1 - alpha) * self.scoring_stats['average_temporal_consistency'] +
            alpha * temporal_consistency.mean().item()
        )
    
    def get_scoring_statistics(self) -> Dict:
        """
        Get comprehensive scoring statistics.
        
        Returns:
            Dictionary with scoring statistics
        """
        stats = self.scoring_stats.copy()
        
        if self.adaptive_weighting:
            stats['adaptive_weights'] = self.weight_controller.get_current_weights()
        
        return stats
    
    def reset_statistics(self):
        """Reset all scoring statistics."""
        self.scoring_stats = {
            'total_scores_computed': 0,
            'average_reconstruction_error': 0.0,
            'average_prediction_error': 0.0,
            'average_temporal_consistency': 0.0,
            'multiscale_contributions': [0.0] * len(self.scale_factors) if self.enable_multiscale else []
        }
        
        if self.adaptive_weighting:
            self.weight_controller.reset()


class ScaleProcessor(nn.Module):
    """
    Multi-scale processor for anomaly detection at different temporal scales.
    
    This module processes anomaly scores at different temporal resolutions
    to capture both fine-grained and coarse-grained anomaly patterns.
    """
    
    def __init__(self, scale_factor: int, hidden_dim: int):
        """
        Initialize scale processor.
        
        Args:
            scale_factor: Temporal scale factor (1, 2, 4, etc.)
            hidden_dim: Hidden dimension for processing
        """
        super().__init__()
        
        self.scale_factor = scale_factor
        self.hidden_dim = hidden_dim
        
        # Scale-specific processing layers
        self.scale_conv = nn.Conv1d(
            in_channels=1,
            out_channels=hidden_dim // 4,
            kernel_size=min(scale_factor * 2 + 1, 7),
            padding=min(scale_factor, 3),
            stride=1
        )
        
        self.scale_norm = nn.LayerNorm(hidden_dim // 4)
        
        self.scale_projection = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.ReLU(),
            nn.Linear(hidden_dim // 8, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process input at specific scale.
        
        Args:
            x: Input tensor [B, T, N]
            
        Returns:
            Scale-processed tensor [B, T, N]
        """
        B, T, N = x.shape
        
        # Reshape for 1D convolution: [B*N, 1, T]
        x_reshaped = x.transpose(1, 2).contiguous().view(B * N, 1, T)
        
        # Apply scale-specific convolution
        conv_out = self.scale_conv(x_reshaped)  # [B*N, hidden_dim//4, T]
        
        # Transpose and normalize
        conv_out = conv_out.transpose(1, 2)  # [B*N, T, hidden_dim//4]
        normalized = self.scale_norm(conv_out)
        
        # Project to single value per time step
        projected = self.scale_projection(normalized)  # [B*N, T, 1]
        
        # Reshape back to original format
        output = projected.squeeze(-1).view(B, N, T).transpose(1, 2)  # [B, T, N]
        
        return output


class TemporalConsistencyAnalyzer(nn.Module):
    """
    Temporal consistency analyzer for regularization in anomaly scoring.
    
    This module analyzes the temporal consistency of reconstructions and predictions
    to provide regularization signals for more robust anomaly detection.
    """
    
    def __init__(self, window_size: int, hidden_dim: int):
        """
        Initialize temporal consistency analyzer.
        
        Args:
            window_size: Size of temporal analysis window
            hidden_dim: Hidden dimension for processing
        """
        super().__init__()
        
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        
        # Temporal difference analyzer
        self.temporal_analyzer = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim // 4,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Consistency scorer
        self.consistency_scorer = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.Tanh(),
            nn.Linear(hidden_dim // 8, 1),
            nn.Sigmoid()
        )
        
    def forward(self,
                original: torch.Tensor,
                reconstructed: torch.Tensor,
                predicted: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Analyze temporal consistency.
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted features [B, 1, N, F]
            timestamps: Timestamps [B, T] (optional)
            
        Returns:
            Temporal consistency scores [B, T, N]
        """
        B, T, N, F = original.shape
        
        # Compute reconstruction quality over time
        recon_quality = torch.nn.functional.mse_loss(reconstructed, original, reduction='none').mean(dim=-1)  # [B, T, N]
        
        # Analyze temporal patterns in reconstruction quality
        consistency_scores = torch.zeros_like(recon_quality)
        
        for n in range(N):
            # Extract time series for each node
            node_quality = recon_quality[:, :, n]  # [B, T]
            
            # Reshape for LSTM: [B, T, 1]
            lstm_input = node_quality.unsqueeze(-1)
            
            # Analyze temporal patterns
            lstm_out, _ = self.temporal_analyzer(lstm_input)  # [B, T, hidden_dim//4]
            
            # Compute consistency scores
            node_consistency = self.consistency_scorer(lstm_out).squeeze(-1)  # [B, T]
            
            consistency_scores[:, :, n] = node_consistency
        
        # Invert consistency scores (higher inconsistency = higher anomaly)
        inconsistency_scores = 1.0 - consistency_scores
        
        return inconsistency_scores


class AdaptiveWeightController:
    """
    Adaptive weight controller for balancing reconstruction and prediction errors.
    
    This controller dynamically adjusts the weights of different error components
    based on their relative magnitudes and training progress.
    """
    
    def __init__(self,
                 initial_recon_weight: float = 0.7,
                 initial_pred_weight: float = 0.3,
                 adaptation_rate: float = 0.01):
        """
        Initialize adaptive weight controller.
        
        Args:
            initial_recon_weight: Initial reconstruction weight
            initial_pred_weight: Initial prediction weight
            adaptation_rate: Rate of weight adaptation
        """
        self.initial_recon_weight = initial_recon_weight
        self.initial_pred_weight = initial_pred_weight
        self.adaptation_rate = adaptation_rate
        
        self.reset()
    
    def get_weights(self, recon_error: float, pred_error: float) -> Dict[str, float]:
        """
        Get adaptive weights based on current errors.
        
        Args:
            recon_error: Current reconstruction error magnitude
            pred_error: Current prediction error magnitude
            
        Returns:
            Dictionary with adaptive weights
        """
        # Update error history
        self.recon_error_history.append(recon_error)
        self.pred_error_history.append(pred_error)
        
        # Keep only recent history
        if len(self.recon_error_history) > 100:
            self.recon_error_history.pop(0)
            self.pred_error_history.pop(0)
        
        # Compute adaptive weights based on relative error magnitudes
        if len(self.recon_error_history) > 10:
            avg_recon = sum(self.recon_error_history[-10:]) / 10
            avg_pred = sum(self.pred_error_history[-10:]) / 10
            
            # Normalize weights based on relative magnitudes
            total_error = avg_recon + avg_pred
            if total_error > 0:
                # Inverse weighting: higher error gets lower weight to balance
                recon_weight = avg_pred / total_error
                pred_weight = avg_recon / total_error
                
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
        self.recon_error_history = []
        self.pred_error_history = []