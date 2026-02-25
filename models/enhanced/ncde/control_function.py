"""
Control Function Network for NCDE implementation.

This module implements the control function network according to formulas 7 and 14
from the THeGraL-AD paper, providing the control mechanism for the differential equation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class ControlFunctionNetwork(nn.Module):
    """
    Control function network for NCDE processing.
    
    Implements the control function f_θ(h_t) according to formula 7:
    dh/dt = f_θ(h_t) * dX/dt
    
    And the enhanced control mechanism from formula 14 with gating and attention.
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 num_layers: int = 3,
                 activation: str = 'tanh',
                 use_layer_norm: bool = True,
                 dropout: float = 0.1):
        """
        Initialize the control function network.
        
        Args:
            input_dim: Input dimension (hidden state dimension)
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (should match input_dim for consistency)
            num_layers: Number of hidden layers
            activation: Activation function ('tanh', 'relu', 'gelu')
            use_layer_norm: Whether to use layer normalization
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Activation function
        if activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")
            
        # Build the network layers
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(self.activation)
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
            
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self.activation)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
                
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Gating mechanism for enhanced control (Formula 14)
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid()
        )
        
        # Attention mechanism for temporal focus
        self.attention_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Softmax(dim=-1)
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize network weights for numerical stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier initialization with small gain for stability
                nn.init.xavier_normal_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(self, 
                hidden_state: torch.Tensor,
                time_derivative: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the control function output.
        
        Args:
            hidden_state: Current hidden state [B, N, D] or [B*N, D]
            time_derivative: Time derivative of input dX/dt [B, N, D] (optional)
            
        Returns:
            Control function output [B, N, D] or [B*N, D]
        """
        # Basic control function f_θ(h_t)
        control_output = self.network(hidden_state)
        
        # Enhanced gating mechanism (Formula 14)
        gate = self.gate_network(hidden_state)
        gated_output = control_output * gate
        
        # Apply attention weighting for temporal focus
        attention_weights = self.attention_network(hidden_state)
        attended_output = gated_output * attention_weights
        
        # If time derivative is provided, apply it (Formula 7: dh/dt = f_θ(h_t) * dX/dt)
        if time_derivative is not None:
            attended_output = attended_output * time_derivative
            
        return attended_output
        
    def compute_jacobian(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Compute the Jacobian of the control function for stability analysis.
        
        Args:
            hidden_state: Current hidden state [B, N, D]
            
        Returns:
            Jacobian matrix [B, N, D, D]
        """
        batch_size, num_nodes, dim = hidden_state.shape
        
        # Enable gradient computation
        hidden_state = hidden_state.requires_grad_(True)
        
        # Compute control function output
        control_output = self.forward(hidden_state)
        
        # Compute Jacobian using autograd
        jacobian = torch.zeros(batch_size, num_nodes, dim, dim, 
                             device=hidden_state.device, dtype=hidden_state.dtype)
        
        for i in range(dim):
            # Compute gradient of i-th output w.r.t. all inputs
            grad_outputs = torch.zeros_like(control_output)
            grad_outputs[:, :, i] = 1.0
            
            grads = torch.autograd.grad(
                outputs=control_output,
                inputs=hidden_state,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True
            )[0]
            
            jacobian[:, :, i, :] = grads
            
        return jacobian
        
    def stability_regularization(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Compute stability regularization term based on Jacobian eigenvalues.
        
        Args:
            hidden_state: Current hidden state [B, N, D]
            
        Returns:
            Regularization loss scalar
        """
        jacobian = self.compute_jacobian(hidden_state)
        
        # Compute eigenvalues of Jacobian
        eigenvalues = torch.linalg.eigvals(jacobian)  # [B, N, D]
        
        # Penalize eigenvalues with large real parts (instability)
        real_parts = eigenvalues.real
        stability_penalty = F.relu(real_parts - 0.1).mean()
        
        return stability_penalty


class AdaptiveControlFunction(ControlFunctionNetwork):
    """
    Adaptive control function that adjusts its behavior based on temporal context.
    
    This extends the basic control function with adaptive mechanisms that
    modify the control behavior based on the temporal evolution patterns.
    """
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 temporal_context_dim: int = 32,
                 **kwargs):
        """
        Initialize adaptive control function.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden layer dimension  
            output_dim: Output dimension
            temporal_context_dim: Dimension for temporal context encoding
            **kwargs: Additional arguments for base class
        """
        super().__init__(input_dim, hidden_dim, output_dim, **kwargs)
        
        self.temporal_context_dim = temporal_context_dim
        
        # Temporal context encoder
        self.context_encoder = nn.Sequential(
            nn.Linear(input_dim, temporal_context_dim),
            nn.ReLU(),
            nn.Linear(temporal_context_dim, temporal_context_dim),
            nn.Tanh()
        )
        
        # Adaptive modulation network
        self.modulation_network = nn.Sequential(
            nn.Linear(temporal_context_dim, hidden_dim),
            nn.Sigmoid()
        )
        
    def forward(self, 
                hidden_state: torch.Tensor,
                time_derivative: Optional[torch.Tensor] = None,
                temporal_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with adaptive modulation.
        
        Args:
            hidden_state: Current hidden state [B, N, D] or [N, D]
            time_derivative: Time derivative dX/dt [B, N, D] or [N, D]
            temporal_context: Temporal context information [B, N, D] or [N, D]
            
        Returns:
            Adaptive control function output [B, N, D] or [N, D]
        """
        # Get base control output
        base_output = super().forward(hidden_state, time_derivative)
        
        # If no temporal context provided, use hidden state
        if temporal_context is None:
            temporal_context = hidden_state
            
        # Ensure temporal context has correct dimensions for context encoder
        # The context encoder expects input_dim, but temporal_context might be different
        if temporal_context.shape[-1] != self.input_dim:
            # Project temporal context to match input_dim
            if not hasattr(self, 'context_projection'):
                self.context_projection = nn.Linear(
                    temporal_context.shape[-1], 
                    self.input_dim,
                    device=temporal_context.device
                )
            temporal_context = self.context_projection(temporal_context)
            
        # Encode temporal context
        context_encoding = self.context_encoder(temporal_context)
        
        # Compute adaptive modulation
        modulation = self.modulation_network(context_encoding)
        
        # Apply modulation to base output
        # Ensure modulation matches base_output dimensions
        if modulation.shape[-1] != base_output.shape[-1]:
            # Project modulation to match base_output
            if not hasattr(self, 'modulation_projection'):
                self.modulation_projection = nn.Linear(
                    modulation.shape[-1],
                    base_output.shape[-1],
                    device=modulation.device
                )
            modulation = self.modulation_projection(modulation)
        
        adaptive_output = base_output * modulation
        
        return adaptive_output