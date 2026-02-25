"""
Numerical Stability module for NCDE processing.

This module implements various numerical stability mechanisms including
gradient clipping, NaN detection, RNN fallback, and gradient checkpointing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, Callable
import warnings
import math


class NumericalStabilizer:
    """
    Numerical stability manager for NCDE processing.
    
    Provides comprehensive stability mechanisms including gradient clipping,
    NaN detection and handling, solver failure recovery, and memory management.
    """
    
    def __init__(self, 
                 gradient_clip_value: float = 1.0,
                 nan_detection: bool = True,
                 stability_threshold: float = 1e6,
                 enable_fallback: bool = True):
        """
        Initialize numerical stabilizer.
        
        Args:
            gradient_clip_value: Maximum gradient norm for clipping
            nan_detection: Whether to enable NaN detection
            stability_threshold: Threshold for detecting numerical instability
            enable_fallback: Whether to enable RNN fallback mechanism
        """
        self.gradient_clip_value = gradient_clip_value
        self.nan_detection = nan_detection
        self.stability_threshold = stability_threshold
        self.enable_fallback = enable_fallback
        
        # Statistics tracking
        self.stats = {
            'nan_detections': 0,
            'gradient_clips': 0,
            'fallback_activations': 0,
            'stability_violations': 0
        }
        
    def check_tensor_stability(self, tensor: torch.Tensor, name: str = "tensor") -> bool:
        """
        Check if a tensor contains stable numerical values.
        
        Args:
            tensor: Tensor to check
            name: Name of tensor for logging
            
        Returns:
            True if tensor is stable, False otherwise
        """
        if not self.nan_detection:
            return True
            
        # Check for NaN values
        if torch.isnan(tensor).any():
            self.stats['nan_detections'] += 1
            warnings.warn(f"NaN detected in {name}")
            return False
            
        # Check for infinite values
        if torch.isinf(tensor).any():
            self.stats['stability_violations'] += 1
            warnings.warn(f"Infinite values detected in {name}")
            return False
            
        # Check for extremely large values
        max_val = torch.abs(tensor).max().item()
        if max_val > self.stability_threshold:
            self.stats['stability_violations'] += 1
            warnings.warn(f"Large values detected in {name}: max={max_val}")
            return False
            
        return True
        
    def stabilize_tensor(self, tensor: torch.Tensor, fallback_value: float = 0.0) -> torch.Tensor:
        """
        Stabilize a tensor by replacing unstable values.
        
        Args:
            tensor: Input tensor
            fallback_value: Value to replace unstable elements with
            
        Returns:
            Stabilized tensor (new tensor, not in-place)
        """
        # Create a copy to avoid in-place operations
        stabilized = tensor.clone()
        
        # Replace NaN values
        nan_mask = torch.isnan(stabilized)
        if nan_mask.any():
            stabilized = torch.where(nan_mask, torch.tensor(fallback_value, device=tensor.device, dtype=tensor.dtype), stabilized)
            
        # Replace infinite values
        inf_mask = torch.isinf(stabilized)
        if inf_mask.any():
            inf_replacement = torch.sign(stabilized) * self.stability_threshold
            inf_replacement = torch.where(torch.isnan(inf_replacement), torch.tensor(fallback_value, device=tensor.device, dtype=tensor.dtype), inf_replacement)
            stabilized = torch.where(inf_mask, inf_replacement, stabilized)
            
        # Clamp extremely large values
        stabilized = torch.clamp(stabilized, -self.stability_threshold, self.stability_threshold)
        
        return stabilized
        
    def clip_gradients(self, parameters) -> float:
        """
        Clip gradients to prevent explosion.
        
        Args:
            parameters: Model parameters
            
        Returns:
            Gradient norm before clipping
        """
        if self.gradient_clip_value <= 0:
            return 0.0
            
        # Compute gradient norm
        total_norm = 0.0
        for p in parameters:
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        
        # Clip gradients if necessary
        if total_norm > self.gradient_clip_value:
            self.stats['gradient_clips'] += 1
            clip_coef = self.gradient_clip_value / (total_norm + 1e-6)
            for p in parameters:
                if p.grad is not None:
                    p.grad.data.mul_(clip_coef)
                    
        return total_norm
        
    def get_stats(self) -> Dict[str, int]:
        """Get stability statistics."""
        return self.stats.copy()
        
    def reset_stats(self):
        """Reset stability statistics."""
        for key in self.stats:
            self.stats[key] = 0


class RNNFallback(nn.Module):
    """
    RNN fallback mechanism for when ODE solving fails.
    
    Provides a stable alternative to ODE integration using LSTM/GRU
    when numerical instability is detected in the ODE solver.
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 num_layers: int = 2,
                 rnn_type: str = 'LSTM',
                 dropout: float = 0.1):
        """
        Initialize RNN fallback mechanism.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden dimension (should match NCDE hidden dim)
            num_layers: Number of RNN layers
            rnn_type: Type of RNN ('LSTM' or 'GRU')
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        
        # Create RNN
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=False
            )
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=False
            )
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
            
        # Output projection to match expected dimensions
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        
        # Initialize weights for stability
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize RNN weights for numerical stability."""
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                # Set forget gate bias to 1 for LSTM
                if self.rnn_type == 'LSTM' and 'bias_ih' in name:
                    n = param.size(0)
                    param.data[n//4:n//2].fill_(1.0)
                    
    def forward(self, 
                input_sequence: torch.Tensor,
                initial_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process sequence using RNN fallback.
        
        Args:
            input_sequence: Input sequence [B, T, N, D] or [B*N, T, D]
            initial_hidden: Initial hidden state (optional)
            
        Returns:
            Processed sequence [B, T, N, D] or [B*N, T, D]
        """
        original_shape = input_sequence.shape
        
        # Reshape for RNN processing if needed
        if len(original_shape) == 4:
            B, T, N, D = original_shape
            input_sequence = input_sequence.view(B * N, T, D)
        else:
            B_N, T, D = original_shape
            
        # Process through RNN
        rnn_output, _ = self.rnn(input_sequence, initial_hidden)
        
        # Project to output dimension
        output = self.output_projection(rnn_output)
        
        # Reshape back to original format
        if len(original_shape) == 4:
            output = output.view(B, T, N, D)
            
        return output


class GradientCheckpointing:
    """
    Gradient checkpointing utility for memory-efficient training.
    
    Implements gradient checkpointing to reduce memory usage during
    backpropagation through long sequences.
    """
    
    def __init__(self, 
                 checkpoint_segments: int = 4,
                 memory_threshold: int = 1000000):
        """
        Initialize gradient checkpointing.
        
        Args:
            checkpoint_segments: Number of segments to checkpoint
            memory_threshold: Memory threshold for enabling checkpointing
        """
        self.checkpoint_segments = checkpoint_segments
        self.memory_threshold = memory_threshold
        
    def should_checkpoint(self, sequence_length: int, batch_size: int, feature_dim: int) -> bool:
        """
        Determine if gradient checkpointing should be used.
        
        Args:
            sequence_length: Length of temporal sequence
            batch_size: Batch size
            feature_dim: Feature dimension
            
        Returns:
            True if checkpointing should be used
        """
        estimated_memory = sequence_length * batch_size * feature_dim
        return estimated_memory > self.memory_threshold
        
    def checkpoint_function(self, 
                          function: Callable,
                          *args,
                          **kwargs) -> torch.Tensor:
        """
        Apply gradient checkpointing to a function.
        
        Args:
            function: Function to checkpoint
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function output with checkpointing
        """
        return torch.utils.checkpoint.checkpoint(function, *args, **kwargs)


class AdaptiveSolver:
    """
    Adaptive ODE solver with automatic method selection and error control.
    
    Automatically selects appropriate ODE solving methods based on the
    problem characteristics and switches methods if instability is detected.
    """
    
    def __init__(self, 
                 primary_method: str = 'dopri5',
                 fallback_methods: list = None,
                 rtol: float = 1e-3,
                 atol: float = 1e-4,
                 max_steps: int = 1000):
        """
        Initialize adaptive solver.
        
        Args:
            primary_method: Primary ODE solving method
            fallback_methods: List of fallback methods to try
            rtol: Relative tolerance
            atol: Absolute tolerance
            max_steps: Maximum number of integration steps
        """
        self.primary_method = primary_method
        self.fallback_methods = fallback_methods or ['euler', 'midpoint', 'rk4']
        self.rtol = rtol
        self.atol = atol
        self.max_steps = max_steps
        
        # Method performance tracking
        self.method_stats = {method: {'successes': 0, 'failures': 0} 
                           for method in [primary_method] + self.fallback_methods}
        
    def solve(self, 
              func: Callable,
              y0: torch.Tensor,
              t: torch.Tensor,
              stabilizer: Optional[NumericalStabilizer] = None) -> torch.Tensor:
        """
        Solve ODE with adaptive method selection.
        
        Args:
            func: ODE function
            y0: Initial condition
            t: Time points
            stabilizer: Numerical stabilizer (optional)
            
        Returns:
            Solution tensor
        """
        methods_to_try = [self.primary_method] + self.fallback_methods
        
        for method in methods_to_try:
            try:
                # Import torchdiffeq dynamically
                try:
                    from torchdiffeq import odeint
                except ImportError:
                    raise ImportError("torchdiffeq not available, cannot use ODE solver")
                
                # Solve with current method
                solution = odeint(
                    func, y0, t,
                    method=method,
                    rtol=self.rtol,
                    atol=self.atol,
                    options={'max_num_steps': self.max_steps}
                )
                
                # Check solution stability
                if stabilizer is not None:
                    if not stabilizer.check_tensor_stability(solution, f"ODE solution ({method})"):
                        self.method_stats[method]['failures'] += 1
                        continue
                        
                # Success
                self.method_stats[method]['successes'] += 1
                return solution
                
            except Exception as e:
                self.method_stats[method]['failures'] += 1
                warnings.warn(f"ODE solver {method} failed: {e}")
                continue
                
        # All methods failed
        raise RuntimeError("All ODE solving methods failed")
        
    def get_method_stats(self) -> Dict[str, Dict[str, int]]:
        """Get method performance statistics."""
        return self.method_stats.copy()
        
    def get_best_method(self) -> str:
        """Get the method with the best success rate."""
        best_method = self.primary_method
        best_rate = 0.0
        
        for method, stats in self.method_stats.items():
            total = stats['successes'] + stats['failures']
            if total > 0:
                rate = stats['successes'] / total
                if rate > best_rate:
                    best_rate = rate
                    best_method = method
                    
        return best_method