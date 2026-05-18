"""
Enhanced Prediction Decoder for THeGraL-AD Model.

This module implements the paper-compliant prediction decoder with:
- Next time step prediction using temporal context from NCDE
- Attention-based prediction mechanism
- Proper output dimensions [B, 1, N, F] for next step prediction
- Integration with temporal graph evolution

Requirements: FR-4.1, 3.3.1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List
import math

from ...core.base_classes import BaseDecoder
from ...core.data_structures import ModelConfig


class EnhancedPredictionDecoder(BaseDecoder):
    """
    Enhanced prediction decoder implementing paper specifications.
    
    This decoder provides:
    1. Next time step prediction using NCDE temporal context
    2. Attention-based prediction mechanism for temporal dependencies
    3. Proper output dimensions [B, 1, N, F] for next step prediction
    4. Integration with graph evolution patterns
    5. Uncertainty estimation for prediction confidence
    
    The decoder takes encoded features from NCDE processing and predicts
    the next time step features while leveraging temporal patterns.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize the enhanced prediction decoder.
        
        Args:
            config: Model configuration containing decoder parameters
        """
        super().__init__(config)
        
        self.hidden_dim = config.hidden_dim
        self.output_dim = config.input_dim  # Predict to original input dimension
        self.num_layers = getattr(config, 'decoder_layers', 2)
        self.dropout_rate = getattr(config, 'decoder_dropout', 0.1)
        
        # Temporal context encoder for prediction
        self.temporal_context_encoder = TemporalContextEncoder(
            hidden_dim=self.hidden_dim,
            context_length=getattr(config, 'prediction_context_length', 5),
            dropout_rate=self.dropout_rate
        )
        
        # Attention-based prediction mechanism
        self.prediction_attention = PredictionAttentionModule(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            num_heads=max(1, self.hidden_dim // 64)
        )
        
        # Graph evolution predictor
        self.graph_evolution_predictor = GraphEvolutionPredictor(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            evolution_steps=3
        )
        
        # Uncertainty estimation module
        self.uncertainty_estimator = PredictionUncertaintyEstimator(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim
        )
        
        # Multi-step prediction capability
        self.multi_step_predictor = MultiStepPredictor(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            max_steps=getattr(config, 'max_prediction_steps', 3)
        )
        
        # Final prediction fusion
        self.prediction_fusion = nn.Sequential(
            nn.Linear(self.output_dim * 3, self.hidden_dim),  # 3 prediction components
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )
        
        # Learnable prediction component weights
        self.prediction_weights = nn.Parameter(torch.ones(3) / 3)  # 3 components
        
        # Initialize weights
        self._initialize_weights()
        
    def get_output_dim(self) -> int:
        """Get the output dimension."""
        return self.output_dim
        
    def _initialize_weights(self):
        """Initialize decoder weights for stable prediction."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Use smaller initialization for prediction stability
                nn.init.xavier_normal_(module.weight, gain=0.3)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                encoded_features: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None,
                edge_index: Optional[torch.Tensor] = None,
                edge_attr: Optional[torch.Tensor] = None,
                num_prediction_steps: int = 1) -> torch.Tensor:
        """
        Predict next time step features from encoded representations.
        
        Args:
            encoded_features: Encoded features from NCDE [B, T, N, hidden_dim]
            timestamps: Timestamps for temporal context [B, T]
            edge_index: Edge connectivity for graph evolution [2, E]
            edge_attr: Edge attributes [E, edge_dim]
            num_prediction_steps: Number of steps to predict (default 1)
            
        Returns:
            Predicted features [B, num_prediction_steps, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Validate input dimensions
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim {self.hidden_dim}, got {D}")
            
        if T == 0:
            # Cannot predict without temporal context
            return torch.zeros(B, num_prediction_steps, N, self.output_dim, 
                             device=encoded_features.device)
            
        # Extract temporal context for prediction
        temporal_context = self.temporal_context_encoder(encoded_features, timestamps)
        
        # Component 1: Attention-based prediction
        attention_prediction = self.prediction_attention(
            encoded_features, temporal_context
        )
        
        # Component 2: Graph evolution prediction
        if edge_index is not None:
            evolution_prediction = self.graph_evolution_predictor(
                encoded_features, edge_index, edge_attr
            )
        else:
            evolution_prediction = attention_prediction
            
        # Component 3: Multi-step prediction
        multi_step_prediction = self.multi_step_predictor(
            encoded_features, num_prediction_steps
        )
        
        # Take only the first step for single-step prediction
        if num_prediction_steps == 1:
            multi_step_prediction = multi_step_prediction[:, 0:1]
            
        # Combine prediction components with learnable weights
        weights = F.softmax(self.prediction_weights, dim=0)
        
        # Ensure all predictions have the same shape for combination
        if attention_prediction.shape[1] != num_prediction_steps:
            attention_prediction = attention_prediction.repeat(1, num_prediction_steps, 1, 1)
        if evolution_prediction.shape[1] != num_prediction_steps:
            evolution_prediction = evolution_prediction.repeat(1, num_prediction_steps, 1, 1)
            
        # Concatenate for fusion
        concatenated_predictions = torch.cat([
            attention_prediction,
            evolution_prediction,
            multi_step_prediction
        ], dim=-1)  # [B, num_prediction_steps, N, output_dim * 3]
        
        # Apply fusion network
        fused_prediction = self.prediction_fusion(concatenated_predictions)
        
        # Ensure output has correct dimensions
        assert fused_prediction.shape == (B, num_prediction_steps, N, self.output_dim), \
            f"Output shape {fused_prediction.shape} != expected {(B, num_prediction_steps, N, self.output_dim)}"
            
        return fused_prediction
        
    def predict_with_uncertainty(self,
                               encoded_features: torch.Tensor,
                               timestamps: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next step with uncertainty estimation.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            timestamps: Timestamps [B, T]
            
        Returns:
            Tuple of (predictions [B, 1, N, output_dim], uncertainties [B, 1, N, output_dim])
        """
        # Get standard prediction
        prediction = self.forward(encoded_features, timestamps, num_prediction_steps=1)
        
        # Estimate uncertainty
        uncertainty = self.uncertainty_estimator(encoded_features)
        
        return prediction, uncertainty
        
    def get_prediction_loss(self,
                          predicted: torch.Tensor,
                          target: torch.Tensor,
                          reduction: str = 'mean') -> torch.Tensor:
        """
        Compute prediction loss with temporal weighting.
        
        Args:
            predicted: Predicted features [B, steps, N, F]
            target: Target features [B, steps, N, F]
            reduction: Loss reduction method ('mean', 'sum', 'none')
            
        Returns:
            Prediction loss scalar or tensor
        """
        # Basic prediction loss (MSE)
        pred_loss = F.mse_loss(predicted, target, reduction='none')
        
        # Add temporal weighting (recent predictions more important)
        if predicted.shape[1] > 1:
            time_weights = torch.linspace(0.5, 1.0, predicted.shape[1], device=predicted.device)
            time_weights = time_weights.view(1, -1, 1, 1)
            pred_loss = pred_loss * time_weights
            
        # Apply reduction
        if reduction == 'mean':
            return pred_loss.mean()
        elif reduction == 'sum':
            return pred_loss.sum()
        else:
            return pred_loss
            
    def get_prediction_statistics(self,
                                predicted: torch.Tensor,
                                target: torch.Tensor) -> Dict:
        """
        Get prediction quality statistics.
        
        Args:
            predicted: Predicted features [B, steps, N, F]
            target: Target features [B, steps, N, F]
            
        Returns:
            Dictionary with prediction statistics
        """
        with torch.no_grad():
            # Basic prediction metrics
            mse = F.mse_loss(predicted, target)
            mae = F.l1_loss(predicted, target)
            
            # Prediction accuracy (correlation)
            pred_flat = predicted.reshape(-1)
            target_flat = target.reshape(-1)
            correlation = torch.corrcoef(torch.stack([pred_flat, target_flat]))[0, 1]
            
            # Component weights
            weights = F.softmax(self.prediction_weights, dim=0)
            
            # Temporal consistency of predictions
            temporal_consistency = 0.0
            if predicted.shape[1] > 1:
                pred_diff = predicted[:, 1:] - predicted[:, :-1]
                target_diff = target[:, 1:] - target[:, :-1]
                temporal_consistency = F.mse_loss(pred_diff, target_diff).item()
                
            return {
                'mse_loss': mse.item(),
                'mae_loss': mae.item(),
                'correlation': correlation.item() if not torch.isnan(correlation) else 0.0,
                'temporal_consistency': temporal_consistency,
                'component_weights': {
                    'attention': weights[0].item(),
                    'evolution': weights[1].item(),
                    'multi_step': weights[2].item()
                }
            }


class TemporalContextEncoder(nn.Module):
    """
    Temporal context encoder for extracting prediction-relevant temporal patterns.
    
    This module analyzes the temporal sequence to extract context information
    that is most relevant for predicting the next time step.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 context_length: int = 5,
                 dropout_rate: float = 0.1):
        """
        Initialize temporal context encoder.
        
        Args:
            hidden_dim: Hidden dimension
            context_length: Length of temporal context to consider
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.context_length = context_length
        
        # LSTM for temporal context extraction
        self.context_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=False
        )
        
        # Attention for context weighting
        self.context_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=max(1, hidden_dim // 64),
            batch_first=True
        )
        
        # Context projection
        self.context_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, 
                encoded_features: torch.Tensor,
                timestamps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Extract temporal context for prediction.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            timestamps: Optional timestamps [B, T]
            
        Returns:
            Temporal context [B, N, hidden_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Use last context_length time steps
        context_start = max(0, T - self.context_length)
        context_features = encoded_features[:, context_start:]  # [B, context_T, N, D]
        
        # Process each node separately
        node_contexts = []
        
        for n in range(N):
            node_sequence = context_features[:, :, n, :]  # [B, context_T, D]
            
            # Extract context using LSTM
            lstm_out, (hidden, _) = self.context_lstm(node_sequence)
            
            # Use final hidden state as context
            node_context = hidden[-1]  # [B, D] (last layer)
            
            # Apply attention to LSTM outputs for refined context
            attended_context, _ = self.context_attention(
                node_context.unsqueeze(1),  # [B, 1, D]
                lstm_out,                   # [B, context_T, D]
                lstm_out                    # [B, context_T, D]
            )
            
            # Project context
            final_context = self.context_projection(attended_context.squeeze(1))  # [B, D]
            node_contexts.append(final_context)
            
        # Stack all node contexts
        temporal_context = torch.stack(node_contexts, dim=1)  # [B, N, D]
        
        return temporal_context


class PredictionAttentionModule(nn.Module):
    """
    Attention-based prediction module for next time step prediction.
    
    This module uses attention mechanisms to focus on the most relevant
    temporal patterns for predicting the next time step.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 num_heads: int = 8):
        """
        Initialize prediction attention module.
        
        Args:
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_heads: Number of attention heads
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Temporal attention for prediction
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Prediction network
        self.prediction_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # context + attended features
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, 
                encoded_features: torch.Tensor,
                temporal_context: torch.Tensor) -> torch.Tensor:
        """
        Apply attention-based prediction.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            temporal_context: Temporal context [B, N, hidden_dim]
            
        Returns:
            Predicted features [B, 1, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        predictions = []
        
        for n in range(N):
            # Get node sequence and context
            node_sequence = encoded_features[:, :, n, :]  # [B, T, D]
            node_context = temporal_context[:, n:n+1, :]  # [B, 1, D]
            
            # Apply attention with context as query
            attended_features, _ = self.temporal_attention(
                node_context,    # query: [B, 1, D]
                node_sequence,   # key: [B, T, D]
                node_sequence    # value: [B, T, D]
            )
            
            # Combine context and attended features
            combined = torch.cat([
                node_context.squeeze(1),      # [B, D]
                attended_features.squeeze(1)  # [B, D]
            ], dim=-1)  # [B, 2*D]
            
            # Generate prediction
            node_prediction = self.prediction_network(combined)  # [B, output_dim]
            predictions.append(node_prediction)
            
        # Stack predictions and add time dimension
        stacked_predictions = torch.stack(predictions, dim=1)  # [B, N, output_dim]
        final_predictions = stacked_predictions.unsqueeze(1)   # [B, 1, N, output_dim]
        
        return final_predictions


class GraphEvolutionPredictor(nn.Module):
    """
    Graph evolution predictor for incorporating graph structure in predictions.
    
    This module predicts how node features will evolve based on the
    graph structure and temporal evolution patterns.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 evolution_steps: int = 3):
        """
        Initialize graph evolution predictor.
        
        Args:
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            evolution_steps: Number of evolution steps to simulate
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.evolution_steps = evolution_steps
        
        # Graph evolution network
        self.evolution_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Neighbor aggregation
        self.neighbor_aggregator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Final prediction projection
        self.prediction_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, 
                encoded_features: torch.Tensor,
                edge_index: Optional[torch.Tensor] = None,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predict using graph evolution.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_dim]
            
        Returns:
            Evolution-based predictions [B, 1, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        
        # Use the last time step as starting point
        current_features = encoded_features[:, -1]  # [B, N, D]
        
        # Simulate evolution steps
        evolved_features = current_features
        
        for step in range(self.evolution_steps):
            # Apply evolution network
            evolved_features = self.evolution_network(evolved_features)
            
            # Aggregate neighbor information if graph structure available
            if edge_index is not None:
                evolved_features = self._aggregate_neighbors(
                    evolved_features, edge_index
                )
                
        # Project to output dimension
        predictions = self.prediction_projection(evolved_features)  # [B, N, output_dim]
        
        # Add time dimension
        return predictions.unsqueeze(1)  # [B, 1, N, output_dim]
        
    def _aggregate_neighbors(self, 
                           features: torch.Tensor,
                           edge_index: torch.Tensor) -> torch.Tensor:
        """
        Aggregate neighbor features for graph evolution.
        
        Args:
            features: Node features [B, N, D]
            edge_index: Edge connectivity [2, E]
            
        Returns:
            Aggregated features [B, N, D]
        """
        B, N, D = features.shape
        
        # THEG may provide flattened temporal indices over B*T*N nodes, while
        # this evolution block operates on the last time-step features [B, N, D].
        # Project global indices back to local node ids when needed.
        local_edge_index = edge_index
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            if int(src.max().item()) >= N or int(dst.max().item()) >= N:
                local_edge_index = torch.stack([torch.remainder(src, N), torch.remainder(dst, N)], dim=0)

        # Simple neighbor aggregation (can be enhanced with GCN layers)
        aggregated = features.clone()
        
        for b in range(B):
            batch_features = features[b]  # [N, D]
            
            # Aggregate neighbors
            for i in range(N):
                # Find neighbors
                neighbors = local_edge_index[1][local_edge_index[0] == i]
                
                if len(neighbors) > 0:
                    # Average neighbor features
                    neighbor_features = batch_features[neighbors]  # [num_neighbors, D]
                    aggregated_neighbor = neighbor_features.mean(dim=0)  # [D]
                    
                    # Combine with self features
                    combined = torch.cat([batch_features[i], aggregated_neighbor], dim=0)
                    aggregated[b, i] = self.neighbor_aggregator(combined)
                    
        return aggregated


class MultiStepPredictor(nn.Module):
    """
    Multi-step prediction module for predicting multiple future time steps.
    
    This module can predict multiple future time steps, which is useful
    for both single-step and multi-step prediction scenarios.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int,
                 max_steps: int = 3):
        """
        Initialize multi-step predictor.
        
        Args:
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            max_steps: Maximum number of prediction steps
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.max_steps = max_steps
        
        # Recurrent predictor for multi-step prediction
        self.predictor_rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        # Step-specific prediction heads
        self.step_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim)
            )
            for _ in range(max_steps)
        ])
        
    def forward(self, 
                encoded_features: torch.Tensor,
                num_steps: int = 1) -> torch.Tensor:
        """
        Predict multiple future steps.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            num_steps: Number of steps to predict
            
        Returns:
            Multi-step predictions [B, num_steps, N, output_dim]
        """
        B, T, N, D = encoded_features.shape
        num_steps = min(num_steps, self.max_steps)
        
        predictions = []
        
        # Process each node separately
        for n in range(N):
            node_sequence = encoded_features[:, :, n, :]  # [B, T, D]
            
            # Use RNN to generate hidden states for prediction
            rnn_out, final_hidden = self.predictor_rnn(node_sequence)
            
            # Generate predictions for each step
            node_predictions = []
            current_hidden = final_hidden[-1].unsqueeze(1)  # [B, 1, D]
            
            for step in range(num_steps):
                # Predict this step
                step_prediction = self.step_predictors[step](current_hidden.squeeze(1))
                node_predictions.append(step_prediction)
                
                # Update hidden state for next step (simple approach)
                if step < num_steps - 1:
                    current_hidden, _ = self.predictor_rnn(current_hidden, final_hidden)
                    
            # Stack step predictions
            node_multi_predictions = torch.stack(node_predictions, dim=1)  # [B, num_steps, output_dim]
            predictions.append(node_multi_predictions)
            
        # Stack all node predictions
        final_predictions = torch.stack(predictions, dim=2)  # [B, num_steps, N, output_dim]
        
        return final_predictions


class PredictionUncertaintyEstimator(nn.Module):
    """
    Uncertainty estimation module for prediction confidence.
    
    This module estimates the uncertainty of predictions, which can be
    used for confidence intervals and anomaly detection.
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 output_dim: int):
        """
        Initialize uncertainty estimator.
        
        Args:
            hidden_dim: Hidden dimension
            output_dim: Output dimension
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Uncertainty estimation network
        self.uncertainty_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Softplus()  # Ensure positive uncertainty values
        )
        
    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Estimate prediction uncertainty.
        
        Args:
            encoded_features: Encoded features [B, T, N, hidden_dim]
            
        Returns:
            Uncertainty estimates [B, 1, N, output_dim]
        """
        # Use the last time step for uncertainty estimation
        last_features = encoded_features[:, -1]  # [B, N, hidden_dim]
        
        # Estimate uncertainty
        uncertainty = self.uncertainty_network(last_features)  # [B, N, output_dim]
        
        # Add time dimension
        return uncertainty.unsqueeze(1)  # [B, 1, N, output_dim]
