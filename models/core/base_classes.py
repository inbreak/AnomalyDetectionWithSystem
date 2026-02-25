"""
Abstract base classes for THeGraL-AD model components.

This module defines the abstract interfaces that all major components
must implement, ensuring consistency and enabling component substitution.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, List, Union
import torch
import torch.nn as nn
from .data_structures import THEGData, ModelConfig, NodeTypeRegistry


class BaseHeterogeneousEncoder(nn.Module, ABC):
    """
    Abstract base class for heterogeneous node encoders.
    
    Heterogeneous encoders must distinguish between continuous and discrete
    node features and apply appropriate encoding strategies for each type.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self, 
                x: torch.Tensor,
                node_type_mask: torch.Tensor) -> torch.Tensor:
        """
        Encode heterogeneous node features.
        
        Args:
            x: Input node features [B, T, N, F]
            node_type_mask: Node type mask [N, num_types]
            
        Returns:
            Encoded features [B, T, N, D]
        """
        pass
        
    @abstractmethod
    def get_output_dim(self) -> int:
        """Get the output dimension of encoded features."""
        pass


class BaseTHEGConstructor(nn.Module, ABC):
    """
    Abstract base class for Temporal Heterogeneous Evolving Graph constructors.
    
    THEG constructors must build temporal graphs with self-temporal and
    neighbor-temporal edges according to the paper formulas.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self,
                node_embeddings: torch.Tensor,
                adjacency_matrix: torch.Tensor,
                timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Construct temporal heterogeneous evolving graph.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_attr, edge_type)
        """
        pass
        
    @abstractmethod
    def build_self_temporal_edges(self,
                                 node_embeddings: torch.Tensor,
                                 timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build self-temporal edges according to formulas 2-3.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        pass
        
    @abstractmethod
    def build_neighbor_temporal_edges(self,
                                     node_embeddings: torch.Tensor,
                                     adjacency_matrix: torch.Tensor,
                                     timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build neighbor-temporal edges according to formulas 4-6.
        
        Args:
            node_embeddings: Node embeddings [B, T, N, D]
            adjacency_matrix: Spatial adjacency [N, N]
            timestamps: Time stamps [B, T]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        pass


class BaseAttentionModule(nn.Module, ABC):
    """
    Abstract base class for attention mechanisms.
    
    Attention modules must implement both node-level and semantic-level
    attention processing for temporal heterogeneous graphs.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                edge_type: torch.Tensor) -> torch.Tensor:
        """
        Apply attention mechanism to graph embeddings.
        
        Args:
            x: Node embeddings [B, T*N, D]
            edge_index: Edge connectivity [2, E]
            edge_attr: Edge attributes [E, edge_dim]
            edge_type: Edge types [E]
            
        Returns:
            Attended embeddings [B, T*N, D]
        """
        pass


class BaseNCDEProcessor(nn.Module, ABC):
    """
    Abstract base class for Neural Controlled Differential Equations processors.
    
    NCDE processors must implement control functions and handle continuous
    temporal evolution with numerical stability guarantees.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self,
                x: torch.Tensor,
                timestamps: torch.Tensor) -> torch.Tensor:
        """
        Process temporal evolution using NCDE.
        
        Args:
            x: Input embeddings [B, T, N, D]
            timestamps: Time stamps [B, T]
            
        Returns:
            Evolved embeddings [B, T, N, D]
        """
        pass
        
    @abstractmethod
    def get_control_function(self) -> nn.Module:
        """Get the control function network."""
        pass
        
    @abstractmethod
    def interpolate(self,
                   x: torch.Tensor,
                   timestamps: torch.Tensor,
                   target_timestamps: torch.Tensor) -> torch.Tensor:
        """
        Interpolate embeddings at target timestamps.
        
        Args:
            x: Input embeddings [B, T, N, D]
            timestamps: Original timestamps [B, T]
            target_timestamps: Target timestamps [B, T']
            
        Returns:
            Interpolated embeddings [B, T', N, D]
        """
        pass


class BaseDecoder(nn.Module, ABC):
    """
    Abstract base class for decoders.
    
    Decoders must transform encoded representations back to the original
    feature space or predict future states.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode embeddings to output space.
        
        Args:
            x: Input embeddings [B, T, N, D]
            
        Returns:
            Decoded outputs [B, T, N, output_dim]
        """
        pass
        
    @abstractmethod
    def get_output_dim(self) -> int:
        """Get the output dimension."""
        pass


class BaseAnomalyScorer(nn.Module, ABC):
    """
    Abstract base class for anomaly scoring mechanisms.
    
    Anomaly scorers must compute comprehensive anomaly scores using
    reconstruction and prediction errors according to paper formulas.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
    @abstractmethod
    def forward(self,
                original: torch.Tensor,
                reconstructed: torch.Tensor,
                predicted: torch.Tensor,
                next_actual: torch.Tensor) -> torch.Tensor:
        """
        Compute anomaly scores.
        
        Args:
            original: Original features [B, T, N, F]
            reconstructed: Reconstructed features [B, T, N, F]
            predicted: Predicted embeddings [B, T-1, N, D]
            next_actual: Actual next embeddings [B, T-1, N, D]
            
        Returns:
            Anomaly scores [B, T, N]
        """
        pass
        
    @abstractmethod
    def compute_reconstruction_error(self,
                                   original: torch.Tensor,
                                   reconstructed: torch.Tensor) -> torch.Tensor:
        """Compute reconstruction error component."""
        pass
        
    @abstractmethod
    def compute_prediction_error(self,
                               predicted: torch.Tensor,
                               actual: torch.Tensor) -> torch.Tensor:
        """Compute prediction error component."""
        pass


class BaseThresholder(ABC):
    """
    Abstract base class for adaptive thresholding strategies.
    
    Thresholders must implement KDE-based adaptive threshold computation
    according to formulas 17-18 in the paper.
    """
    
    def __init__(self, config: ModelConfig):
        self.config = config
        
    @abstractmethod
    def fit(self, anomaly_scores: torch.Tensor) -> None:
        """
        Fit the thresholder to anomaly scores.
        
        Args:
            anomaly_scores: Training anomaly scores for threshold estimation
        """
        pass
        
    @abstractmethod
    def compute_threshold(self,
                         scores: torch.Tensor,
                         adaptive: bool = True) -> float:
        """
        Compute adaptive threshold for anomaly detection.
        
        Args:
            scores: Current anomaly scores
            adaptive: Whether to use adaptive thresholding
            
        Returns:
            Computed threshold value
        """
        pass
        
    @abstractmethod
    def get_kde_parameters(self) -> Dict:
        """Get current KDE parameters."""
        pass


class BaseModelValidator(ABC):
    """
    Abstract base class for model validation utilities.
    
    Validators ensure that model components satisfy mathematical
    properties and maintain numerical stability.
    """
    
    @abstractmethod
    def validate_dimensions(self, 
                          inputs: Dict[str, torch.Tensor],
                          outputs: Dict[str, torch.Tensor]) -> bool:
        """Validate input/output dimension consistency."""
        pass
        
    @abstractmethod
    def validate_numerical_stability(self,
                                   tensors: List[torch.Tensor]) -> bool:
        """Check for NaN/Inf values and numerical stability."""
        pass
        
    @abstractmethod
    def validate_mathematical_properties(self,
                                       component_name: str,
                                       inputs: Dict,
                                       outputs: Dict) -> bool:
        """Validate component-specific mathematical properties."""
        pass


# Utility functions for component registration and factory patterns

class ComponentRegistry:
    """Registry for managing component implementations."""
    
    def __init__(self):
        self._encoders: Dict[str, type] = {}
        self._constructors: Dict[str, type] = {}
        self._attention_modules: Dict[str, type] = {}
        self._ncde_processors: Dict[str, type] = {}
        self._decoders: Dict[str, type] = {}
        self._scorers: Dict[str, type] = {}
        self._thresholders: Dict[str, type] = {}
        
    def register_encoder(self, name: str, encoder_class: type):
        """Register a heterogeneous encoder implementation."""
        if not issubclass(encoder_class, BaseHeterogeneousEncoder):
            raise ValueError(f"Encoder must inherit from BaseHeterogeneousEncoder")
        self._encoders[name] = encoder_class
        
    def register_constructor(self, name: str, constructor_class: type):
        """Register a THEG constructor implementation."""
        if not issubclass(constructor_class, BaseTHEGConstructor):
            raise ValueError(f"Constructor must inherit from BaseTHEGConstructor")
        self._constructors[name] = constructor_class
        
    def register_attention(self, name: str, attention_class: type):
        """Register an attention module implementation."""
        if not issubclass(attention_class, BaseAttentionModule):
            raise ValueError(f"Attention must inherit from BaseAttentionModule")
        self._attention_modules[name] = attention_class
        
    def register_ncde(self, name: str, ncde_class: type):
        """Register an NCDE processor implementation."""
        if not issubclass(ncde_class, BaseNCDEProcessor):
            raise ValueError(f"NCDE must inherit from BaseNCDEProcessor")
        self._ncde_processors[name] = ncde_class
        
    def register_decoder(self, name: str, decoder_class: type):
        """Register a decoder implementation."""
        if not issubclass(decoder_class, BaseDecoder):
            raise ValueError(f"Decoder must inherit from BaseDecoder")
        self._decoders[name] = decoder_class
        
    def register_scorer(self, name: str, scorer_class: type):
        """Register an anomaly scorer implementation."""
        if not issubclass(scorer_class, BaseAnomalyScorer):
            raise ValueError(f"Scorer must inherit from BaseAnomalyScorer")
        self._scorers[name] = scorer_class
        
    def register_thresholder(self, name: str, thresholder_class: type):
        """Register a thresholder implementation."""
        if not issubclass(thresholder_class, BaseThresholder):
            raise ValueError(f"Thresholder must inherit from BaseThresholder")
        self._thresholders[name] = thresholder_class
        
    def get_encoder(self, name: str) -> type:
        """Get registered encoder class."""
        if name not in self._encoders:
            raise ValueError(f"Encoder '{name}' not registered")
        return self._encoders[name]
        
    def get_constructor(self, name: str) -> type:
        """Get registered constructor class."""
        if name not in self._constructors:
            raise ValueError(f"Constructor '{name}' not registered")
        return self._constructors[name]
        
    def list_components(self) -> Dict[str, List[str]]:
        """List all registered components."""
        return {
            'encoders': list(self._encoders.keys()),
            'constructors': list(self._constructors.keys()),
            'attention_modules': list(self._attention_modules.keys()),
            'ncde_processors': list(self._ncde_processors.keys()),
            'decoders': list(self._decoders.keys()),
            'scorers': list(self._scorers.keys()),
            'thresholders': list(self._thresholders.keys())
        }


# Global component registry instance
component_registry = ComponentRegistry()