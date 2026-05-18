"""
Complete NCDE Processor implementation.

This module implements the complete Neural Controlled Differential Equations
processor with control functions, time interpolation, and numerical stability
mechanisms according to the THeGraL-AD paper requirements.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, Callable
import warnings
import math

from .control_function import ControlFunctionNetwork, AdaptiveControlFunction
from .interpolation import TimeInterpolator, TemporalPositionEncoder
from .stability import NumericalStabilizer, RNNFallback, GradientCheckpointing, AdaptiveSolver


class NCDEProcessor(nn.Module):
    """
    Complete NCDE processor for temporal graph evolution.
    
    Implements Neural Controlled Differential Equations with:
    - Control function network (Formula 7, 14)
    - Time interpolation for non-uniform sampling
    - Numerical stability mechanisms
    - RNN fallback for solver failures
    - Gradient checkpointing for memory efficiency
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 solver: str = 'dopri5',
                 rtol: float = 1e-3,
                 atol: float = 1e-4,
                 interpolation_method: str = 'cubic',
                 use_adaptive_control: bool = True,
                 gradient_clip_value: float = 1.0,
                 enable_checkpointing: bool = True,
                 checkpoint_segments: int = 4):
        """
        Initialize NCDE processor.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden state dimension
            output_dim: Output dimension
            solver: ODE solver method ('dopri5', 'euler', 'rk4', etc.)
            rtol: Relative tolerance for ODE solver
            atol: Absolute tolerance for ODE solver
            interpolation_method: Time interpolation method ('linear', 'cubic', 'neural')
            use_adaptive_control: Whether to use adaptive control function
            gradient_clip_value: Gradient clipping threshold
            enable_checkpointing: Whether to use gradient checkpointing
            checkpoint_segments: Number of checkpointing segments
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.interpolation_method = interpolation_method
        self.use_adaptive_control = use_adaptive_control
        
        # Control function network
        if use_adaptive_control:
            self.control_function = AdaptiveControlFunction(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim * 2,
                output_dim=hidden_dim,
                temporal_context_dim=32
            )
        else:
            self.control_function = ControlFunctionNetwork(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim * 2,
                output_dim=hidden_dim
            )
            
        # Time interpolation
        self.time_interpolator = TimeInterpolator(
            feature_dim=input_dim,
            interpolation_method=interpolation_method,
            learnable_interpolation=(interpolation_method == 'neural'),
            temporal_encoding_dim=32
        )
        
        # Initial state network
        self.initial_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Output projection network
        self.output_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Numerical stability components
        self.stabilizer = NumericalStabilizer(
            gradient_clip_value=gradient_clip_value,
            nan_detection=True,
            stability_threshold=1e6,
            enable_fallback=True
        )
        
        # RNN fallback mechanism
        self.rnn_fallback = RNNFallback(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            rnn_type='LSTM'
        )
        
        # Adaptive ODE solver
        self.adaptive_solver = AdaptiveSolver(
            primary_method=solver,
            fallback_methods=['euler', 'midpoint', 'rk4'],
            rtol=rtol,
            atol=atol
        )
        
        # Gradient checkpointing
        if enable_checkpointing:
            self.checkpointing = GradientCheckpointing(
                checkpoint_segments=checkpoint_segments,
                memory_threshold=1000000
            )
        else:
            self.checkpointing = None
            
        # Temporal position encoder for enhanced processing
        self.temporal_encoder = TemporalPositionEncoder(32)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights for numerical stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                node_features: torch.Tensor,
                timestamps: torch.Tensor,
                edge_index: Optional[torch.Tensor] = None,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process temporal node features using NCDE.
        
        Args:
            node_features: Node features [B, T, N, D]
            timestamps: Timestamps [B, T]
            edge_index: Edge connectivity [2, E] (optional)
            edge_attr: Edge attributes [E, edge_dim] (optional)
            
        Returns:
            Processed features [B, T, N, output_dim]
        """
        B, T, N, D = node_features.shape
        
        # Check if we should use gradient checkpointing
        use_checkpointing = (
            self.checkpointing is not None and 
            self.checkpointing.should_checkpoint(T, B, D)
        )
        
        if use_checkpointing:
            return self._forward_with_checkpointing(node_features, timestamps, edge_index, edge_attr)
        else:
            return self._forward_standard(node_features, timestamps, edge_index, edge_attr)
            
    def _forward_standard(self, 
                         node_features: torch.Tensor,
                         timestamps: torch.Tensor,
                         edge_index: Optional[torch.Tensor] = None,
                         edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Standard forward pass without checkpointing."""
        B, T, N, D = node_features.shape
        
        try:
            # Step 1: Time interpolation for uniform sampling
            if T > 1:
                # Create uniform time grid
                t_start = timestamps[:, 0]  # [B]
                t_end = timestamps[:, -1]   # [B]
                
                uniform_times = []
                for b in range(B):
                    t_uniform = torch.linspace(t_start[b], t_end[b], T, device=timestamps.device)
                    uniform_times.append(t_uniform)
                uniform_timestamps = torch.stack(uniform_times, dim=0)  # [B, T]
                
                # Interpolate features to uniform grid
                interpolated_features = self.time_interpolator(
                    node_features, timestamps, uniform_timestamps
                )
            else:
                interpolated_features = node_features
                uniform_timestamps = timestamps
                
            # Step 2: Initialize hidden states
            initial_states = self.initial_network(interpolated_features[:, 0])  # [B, N, hidden_dim]
            
            # Step 3: NCDE evolution
            evolved_states = self._ncde_evolution(
                interpolated_features, 
                uniform_timestamps, 
                initial_states
            )
            
            # Step 4: Output projection
            output = self.output_network(evolved_states)  # [B, T, N, output_dim]
            
            # Step 5: Stability check
            if not self.stabilizer.check_tensor_stability(output, "NCDE output"):
                warnings.warn("NCDE output unstable, using RNN fallback")
                return self._fallback_processing(node_features)
                
            return output
            
        except Exception as e:
            warnings.warn(f"NCDE processing failed: {e}, using RNN fallback")
            self.stabilizer.stats['fallback_activations'] += 1
            return self._fallback_processing(node_features)
            
    def _forward_with_checkpointing(self, 
                                   node_features: torch.Tensor,
                                   timestamps: torch.Tensor,
                                   edge_index: Optional[torch.Tensor] = None,
                                   edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass with gradient checkpointing."""
        return self.checkpointing.checkpoint_function(
            self._forward_standard,
            node_features,
            timestamps,
            edge_index,
            edge_attr
        )
        
    def _ncde_evolution(self, 
                       features: torch.Tensor,
                       timestamps: torch.Tensor,
                       initial_states: torch.Tensor) -> torch.Tensor:
        """
        Perform NCDE evolution using ODE integration.
        
        Args:
            features: Interpolated features [B, T, N, D]
            timestamps: Uniform timestamps [B, T]
            initial_states: Initial hidden states [B, N, hidden_dim]
            
        Returns:
            Evolved states [B, T, N, hidden_dim]
        """
        B, T, N, _ = features.shape
        
        # Prepare for ODE integration
        evolved_states = torch.zeros(B, T, N, self.hidden_dim, device=features.device)
        evolved_states[:, 0] = initial_states
        
        # Process each batch separately for stability
        for b in range(B):
            batch_features = features[b]      # [T, N, D]
            batch_timestamps = timestamps[b]  # [T]
            batch_initial = initial_states[b] # [N, hidden_dim]
            
            try:
                # Define ODE function for this batch
                def ode_func(t_val, y):
                    # y shape: [N, hidden_dim]
                    # Find current time step for interpolation
                    t_idx = torch.searchsorted(batch_timestamps, t_val)
                    t_idx = torch.clamp(t_idx, 0, T - 1)
                    
                    # Get current features and compute time derivative
                    current_features = batch_features[t_idx]  # [N, D]
                    
                    # Compute time derivative of features (dX/dt)
                    if t_idx > 0 and t_idx < T - 1:
                        dt = batch_timestamps[t_idx + 1] - batch_timestamps[t_idx - 1]
                        if dt > 0:
                            dX_dt = (batch_features[t_idx + 1] - batch_features[t_idx - 1]) / dt
                        else:
                            dX_dt = torch.zeros_like(current_features)
                    else:
                        dX_dt = torch.zeros_like(current_features)
                    
                    # Apply control function: dh/dt = f_θ(h_t) * dX/dt
                    if self.use_adaptive_control:
                        control_output = self.control_function(y, dX_dt, current_features)
                    else:
                        control_output = self.control_function(y, dX_dt)
                    
                    # Stability check - create new tensor to avoid in-place operations
                    control_output = self.stabilizer.stabilize_tensor(control_output)
                    
                    return control_output
                
                # Solve ODE for this batch
                solution = self.adaptive_solver.solve(
                    ode_func,
                    batch_initial,
                    batch_timestamps,
                    self.stabilizer
                )
                
                # `torchdiffeq.odeint` style solvers already return [T, N, hidden_dim]
                # for our current setup. Some fallback solvers may still produce
                # [N, T, hidden_dim], so normalize shape explicitly instead of
                # blindly transposing and introducing a T/N swap bug.
                if solution.shape == (T, N, self.hidden_dim):
                    evolved_states[b] = solution
                elif solution.shape == (N, T, self.hidden_dim):
                    evolved_states[b] = solution.transpose(0, 1)
                else:
                    raise RuntimeError(
                        f"Unexpected ODE solution shape {tuple(solution.shape)}; "
                        f"expected {(T, N, self.hidden_dim)} or {(N, T, self.hidden_dim)}"
                    )
                
            except Exception as e:
                warnings.warn(f"ODE solving failed for batch {b}: {e}")
                # Use simple evolution as fallback
                evolved_states[b] = self._simple_evolution(
                    batch_features, batch_timestamps, batch_initial
                )
                
        return evolved_states
        
    def _simple_evolution(self, 
                         features: torch.Tensor,
                         timestamps: torch.Tensor,
                         initial_state: torch.Tensor) -> torch.Tensor:
        """
        Simple evolution fallback when ODE solving fails.
        
        Args:
            features: Features [T, N, D]
            timestamps: Timestamps [T]
            initial_state: Initial state [N, hidden_dim]
            
        Returns:
            Evolved states [T, N, hidden_dim]
        """
        T, N, _ = features.shape
        evolved = torch.zeros(T, N, self.hidden_dim, device=features.device)
        evolved[0] = initial_state
        
        for t in range(1, T):
            dt = timestamps[t] - timestamps[t - 1]
            
            # Simple Euler step
            current_state = evolved[t - 1]
            
            # Compute control function
            if self.use_adaptive_control:
                control_output = self.control_function(current_state, None, features[t])
            else:
                control_output = self.control_function(current_state)
            
            # Euler update: h_{t+1} = h_t + dt * f(h_t)
            next_state = current_state + dt * control_output
            
            # Stability check - create new tensor to avoid in-place operations
            evolved[t] = self.stabilizer.stabilize_tensor(next_state)
            
        return evolved
        
    def _fallback_processing(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        Fallback processing using RNN when NCDE fails.
        
        Args:
            node_features: Input features [B, T, N, D]
            
        Returns:
            Processed features [B, T, N, output_dim]
        """
        # Use RNN fallback
        rnn_output = self.rnn_fallback(node_features)
        
        # Project to output dimension if needed
        if rnn_output.shape[-1] != self.output_dim:
            # Create projection layer if it doesn't exist
            if not hasattr(self, 'fallback_projection'):
                self.fallback_projection = nn.Linear(
                    rnn_output.shape[-1], 
                    self.output_dim,
                    device=rnn_output.device
                )
            rnn_output = self.fallback_projection(rnn_output)
        else:
            # Use existing output network
            rnn_output = self.output_network(rnn_output)
            
        return rnn_output
        
    def get_stability_stats(self) -> Dict[str, Any]:
        """Get numerical stability statistics."""
        stats = {
            'stabilizer_stats': self.stabilizer.get_stats(),
            'solver_stats': self.adaptive_solver.get_method_stats(),
            'best_solver': self.adaptive_solver.get_best_method()
        }
        return stats
        
    def reset_stability_stats(self):
        """Reset all stability statistics."""
        self.stabilizer.reset_stats()
        
    def set_solver_method(self, method: str):
        """Change the primary ODE solver method."""
        self.solver = method
        self.adaptive_solver.primary_method = method
        
    def enable_gradient_checkpointing(self, enable: bool = True):
        """Enable or disable gradient checkpointing."""
        if enable and self.checkpointing is None:
            self.checkpointing = GradientCheckpointing()
        elif not enable:
            self.checkpointing = None
