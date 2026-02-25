"""
Time Interpolation module for NCDE processing.

This module implements time interpolation mechanisms for handling non-uniform
time sampling and irregular time intervals in temporal graph data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import math


class TimeInterpolator(nn.Module):
    """
    Time interpolation module for NCDE processing.
    
    Handles non-uniform time sampling by providing smooth interpolation
    between observed time points, enabling continuous temporal evolution.
    """
    
    def __init__(self, 
                 feature_dim: int,
                 interpolation_method: str = 'cubic',
                 learnable_interpolation: bool = True,
                 temporal_encoding_dim: int = 32):
        """
        Initialize the time interpolator.
        
        Args:
            feature_dim: Dimension of features to interpolate
            interpolation_method: Method for interpolation ('linear', 'cubic', 'neural')
            learnable_interpolation: Whether to use learnable interpolation weights
            temporal_encoding_dim: Dimension for temporal position encoding
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.interpolation_method = interpolation_method
        self.learnable_interpolation = learnable_interpolation
        self.temporal_encoding_dim = temporal_encoding_dim
        
        # Temporal position encoding
        self.temporal_encoder = TemporalPositionEncoder(temporal_encoding_dim)
        
        if learnable_interpolation:
            # Learnable interpolation network
            self.interpolation_network = nn.Sequential(
                nn.Linear(feature_dim + temporal_encoding_dim, feature_dim * 2),
                nn.ReLU(),
                nn.Linear(feature_dim * 2, feature_dim),
                nn.Tanh()
            )
            
            # Interpolation weight network
            self.weight_network = nn.Sequential(
                nn.Linear(temporal_encoding_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
            
    def forward(self, 
                features: torch.Tensor,
                timestamps: torch.Tensor,
                query_times: torch.Tensor) -> torch.Tensor:
        """
        Interpolate features at query time points.
        
        Args:
            features: Input features [B, T, N, D]
            timestamps: Timestamps for input features [B, T]
            query_times: Query time points [B, T_query]
            
        Returns:
            Interpolated features [B, T_query, N, D]
        """
        B, T, N, D = features.shape
        T_query = query_times.shape[1]
        
        if self.interpolation_method == 'linear':
            return self._linear_interpolation(features, timestamps, query_times)
        elif self.interpolation_method == 'cubic':
            return self._cubic_interpolation(features, timestamps, query_times)
        elif self.interpolation_method == 'neural':
            return self._neural_interpolation(features, timestamps, query_times)
        else:
            raise ValueError(f"Unsupported interpolation method: {self.interpolation_method}")
            
    def _linear_interpolation(self, 
                            features: torch.Tensor,
                            timestamps: torch.Tensor,
                            query_times: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between time points."""
        B, T, N, D = features.shape
        T_query = query_times.shape[1]
        
        interpolated = torch.zeros(B, T_query, N, D, device=features.device)
        
        for b in range(B):
            for t_q in range(T_query):
                query_time = query_times[b, t_q]
                
                # Find surrounding time points
                left_idx = torch.searchsorted(timestamps[b], query_time, right=False) - 1
                right_idx = left_idx + 1
                
                # Handle boundary cases
                if left_idx < 0:
                    interpolated[b, t_q] = features[b, 0]
                elif right_idx >= T:
                    interpolated[b, t_q] = features[b, -1]
                else:
                    # Linear interpolation
                    t_left = timestamps[b, left_idx]
                    t_right = timestamps[b, right_idx]
                    
                    if t_right == t_left:
                        weight = 0.5
                    else:
                        weight = (query_time - t_left) / (t_right - t_left)
                    
                    interpolated[b, t_q] = (
                        (1 - weight) * features[b, left_idx] + 
                        weight * features[b, right_idx]
                    )
                    
        return interpolated
        
    def _cubic_interpolation(self, 
                           features: torch.Tensor,
                           timestamps: torch.Tensor,
                           query_times: torch.Tensor) -> torch.Tensor:
        """Cubic spline interpolation between time points."""
        B, T, N, D = features.shape
        T_query = query_times.shape[1]
        
        interpolated = torch.zeros(B, T_query, N, D, device=features.device)
        
        for b in range(B):
            for t_q in range(T_query):
                query_time = query_times[b, t_q]
                
                # Find surrounding time points (need 4 points for cubic)
                center_idx = torch.searchsorted(timestamps[b], query_time, right=False)
                
                # Get 4 surrounding points
                indices = []
                for offset in [-1, 0, 1, 2]:
                    idx = center_idx + offset
                    idx = torch.clamp(idx, 0, T - 1)
                    indices.append(idx)
                
                # Cubic interpolation using Catmull-Rom spline
                t_points = timestamps[b, indices]
                f_points = features[b, indices]  # [4, N, D]
                
                interpolated[b, t_q] = self._catmull_rom_interpolation(
                    query_time, t_points, f_points
                )
                
        return interpolated
        
    def _catmull_rom_interpolation(self, 
                                 query_time: torch.Tensor,
                                 time_points: torch.Tensor,
                                 feature_points: torch.Tensor) -> torch.Tensor:
        """Catmull-Rom spline interpolation."""
        # Normalize time to [0, 1] interval
        t0, t1, t2, t3 = time_points
        
        if t2 == t1:
            return feature_points[1]
            
        t = (query_time - t1) / (t2 - t1)
        t2 = t * t
        t3 = t2 * t
        
        # Catmull-Rom basis functions
        b0 = -0.5 * t3 + t2 - 0.5 * t
        b1 = 1.5 * t3 - 2.5 * t2 + 1.0
        b2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        b3 = 0.5 * t3 - 0.5 * t2
        
        # Interpolate
        result = (b0 * feature_points[0] + 
                 b1 * feature_points[1] + 
                 b2 * feature_points[2] + 
                 b3 * feature_points[3])
        
        return result
        
    def _neural_interpolation(self, 
                            features: torch.Tensor,
                            timestamps: torch.Tensor,
                            query_times: torch.Tensor) -> torch.Tensor:
        """Neural network-based interpolation."""
        if not self.learnable_interpolation:
            raise ValueError("Neural interpolation requires learnable_interpolation=True")
            
        B, T, N, D = features.shape
        T_query = query_times.shape[1]
        
        interpolated = torch.zeros(B, T_query, N, D, device=features.device)
        
        for b in range(B):
            for t_q in range(T_query):
                query_time = query_times[b, t_q]
                
                # Find nearest neighbors
                time_diffs = torch.abs(timestamps[b] - query_time)
                _, nearest_indices = torch.topk(time_diffs, k=min(4, T), largest=False)
                
                # Get temporal encoding for query time
                temporal_encoding = self.temporal_encoder(query_time.unsqueeze(0))
                
                # Interpolate using neural network
                interpolated_features = torch.zeros(N, D, device=features.device)
                
                for n in range(N):
                    # Gather features from nearest neighbors
                    neighbor_features = features[b, nearest_indices, n]  # [k, D]
                    
                    # Compute interpolation weights
                    weights = []
                    for idx in nearest_indices:
                        time_diff = torch.abs(timestamps[b, idx] - query_time)
                        time_encoding = self.temporal_encoder(time_diff.unsqueeze(0))
                        weight = self.weight_network(time_encoding)
                        weights.append(weight)
                    
                    weights = torch.cat(weights, dim=0)  # [k, 1]
                    weights = F.softmax(weights, dim=0)
                    
                    # Weighted combination of neighbor features
                    weighted_features = (neighbor_features * weights).sum(dim=0)
                    
                    # Apply neural interpolation network
                    combined_input = torch.cat([weighted_features, temporal_encoding.squeeze(0)], dim=0)
                    interpolated_features[n] = self.interpolation_network(combined_input)
                
                interpolated[b, t_q] = interpolated_features
                
        return interpolated


class TemporalPositionEncoder(nn.Module):
    """
    Temporal position encoder using sinusoidal encoding.
    
    Encodes temporal positions using sine and cosine functions of different frequencies,
    similar to positional encoding in Transformers but adapted for continuous time.
    """
    
    def __init__(self, encoding_dim: int, max_time: float = 10000.0):
        """
        Initialize temporal position encoder.
        
        Args:
            encoding_dim: Dimension of temporal encoding
            max_time: Maximum time value for normalization
        """
        super().__init__()
        
        self.encoding_dim = encoding_dim
        self.max_time = max_time
        
        # Create frequency matrix
        div_term = torch.exp(torch.arange(0, encoding_dim, 2).float() * 
                           -(math.log(10000.0) / encoding_dim))
        self.register_buffer('div_term', div_term)
        
    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """
        Encode timestamps into positional encodings.
        
        Args:
            timestamps: Timestamps to encode [..., 1] or [...]
            
        Returns:
            Temporal encodings [..., encoding_dim]
        """
        # Normalize timestamps
        normalized_time = timestamps / self.max_time
        
        # Ensure timestamps have the right shape
        if len(normalized_time.shape) == 0:
            normalized_time = normalized_time.unsqueeze(0)
        if normalized_time.shape[-1] != 1:
            normalized_time = normalized_time.unsqueeze(-1)
            
        # Create encoding
        encoding = torch.zeros(*normalized_time.shape[:-1], self.encoding_dim, 
                             device=timestamps.device)
        
        # Apply sine to even indices
        encoding[..., 0::2] = torch.sin(normalized_time * self.div_term)
        
        # Apply cosine to odd indices
        if self.encoding_dim > 1:
            encoding[..., 1::2] = torch.cos(normalized_time * self.div_term[:self.encoding_dim//2])
            
        return encoding


class AdaptiveTimeStep(nn.Module):
    """
    Adaptive time step selection for ODE solving.
    
    Learns to select appropriate time steps based on the local dynamics
    and complexity of the temporal evolution.
    """
    
    def __init__(self, 
                 feature_dim: int,
                 min_step: float = 1e-4,
                 max_step: float = 1.0):
        """
        Initialize adaptive time step selector.
        
        Args:
            feature_dim: Dimension of input features
            min_step: Minimum allowed time step
            max_step: Maximum allowed time step
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.min_step = min_step
        self.max_step = max_step
        
        # Network to predict optimal time step
        self.step_predictor = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),  # Current and derivative
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, 
                current_state: torch.Tensor,
                derivative: torch.Tensor) -> torch.Tensor:
        """
        Predict optimal time step based on current state and derivative.
        
        Args:
            current_state: Current state [B, N, D]
            derivative: Time derivative [B, N, D]
            
        Returns:
            Predicted time steps [B, N, 1]
        """
        # Combine current state and derivative
        combined_input = torch.cat([current_state, derivative], dim=-1)
        
        # Predict normalized step size
        normalized_step = self.step_predictor(combined_input)
        
        # Scale to actual step size range
        step_size = self.min_step + normalized_step * (self.max_step - self.min_step)
        
        return step_size