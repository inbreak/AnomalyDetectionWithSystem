"""
Core data structures for THeGraL-AD model optimization.

This module defines the fundamental data structures used throughout the enhanced
model architecture, including node representations, temporal edges, graph data,
and model configuration.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union, Tuple, Any
import torch
from enum import Enum
import json
import yaml
import os
from pathlib import Path


class NodeType(Enum):
    """Enumeration of node types for heterogeneous processing."""
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"


class EdgeType(Enum):
    """Enumeration of edge types in temporal heterogeneous graphs."""
    SELF_TEMPORAL = 0
    NEIGHBOR_TEMPORAL = 1
    SPATIAL = 2


@dataclass
class NodeInfo:
    """
    Information about a single node in the heterogeneous graph.
    
    Attributes:
        node_id: Unique identifier for the node
        node_type: Type of node (continuous or discrete features)
        feature_dim: Dimension of features for this node
        temporal_weight: Weight for temporal connections (default 1.0)
    """
    node_id: int
    node_type: NodeType
    feature_dim: int
    temporal_weight: float = 1.0
    
    def __post_init__(self):
        """Validate node information after initialization."""
        if self.node_id < 0:
            raise ValueError(f"node_id must be non-negative, got {self.node_id}")
        if self.feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {self.feature_dim}")
        if not 0.0 <= self.temporal_weight <= 1.0:
            raise ValueError(f"temporal_weight must be in [0,1], got {self.temporal_weight}")


@dataclass
class TemporalEdge:
    """
    Representation of a temporal edge in the THEG structure.
    
    Attributes:
        source: Source node ID
        target: Target node ID  
        edge_type: Type of temporal edge
        weight: Edge weight
        timestamp: Timestamp for this edge
        decay_factor: Temporal decay factor (lambda in paper)
    """
    source: int
    target: int
    edge_type: EdgeType
    weight: float
    timestamp: float
    decay_factor: float = 0.9
    
    def __post_init__(self):
        """Validate temporal edge after initialization."""
        if self.source < 0 or self.target < 0:
            raise ValueError("Source and target node IDs must be non-negative")
        if not 0.0 <= self.decay_factor <= 1.0:
            raise ValueError(f"decay_factor must be in [0,1], got {self.decay_factor}")


class NodeTypeRegistry:
    """
    Registry for managing node type information and embeddings.
    
    This class maintains the mapping between node IDs and their types,
    and provides type-specific embeddings for heterogeneous processing.
    """
    
    def __init__(self, num_nodes: int, embedding_dim: int = 32):
        """
        Initialize the node type registry.
        
        Args:
            num_nodes: Total number of nodes in the graph
            embedding_dim: Dimension of type embeddings
        """
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        
        # Lists to track node types
        self.continuous_nodes: List[int] = []
        self.discrete_nodes: List[int] = []
        
        # Node type mapping
        self._node_type_map: Dict[int, NodeType] = {}
        
        # Type embeddings (initialized when needed)
        self._type_embeddings: Optional[torch.Tensor] = None
        
    def register_node(self, node_id: int, node_type: NodeType) -> None:
        """Register a node with its type."""
        if node_id < 0 or node_id >= self.num_nodes:
            raise ValueError(f"node_id {node_id} out of range [0, {self.num_nodes})")
            
        self._node_type_map[node_id] = node_type
        
        if node_type == NodeType.CONTINUOUS:
            if node_id not in self.continuous_nodes:
                self.continuous_nodes.append(node_id)
        elif node_type == NodeType.DISCRETE:
            if node_id not in self.discrete_nodes:
                self.discrete_nodes.append(node_id)
                
    def get_node_type(self, node_id: int) -> NodeType:
        """Get the type of a specific node."""
        if node_id not in self._node_type_map:
            raise ValueError(f"Node {node_id} not registered")
        return self._node_type_map[node_id]
        
    def get_type_mask(self, device: torch.device) -> torch.Tensor:
        """
        Get a mask tensor indicating node types.
        
        Returns:
            Tensor of shape [num_nodes, 2] where [:, 0] indicates continuous
            nodes and [:, 1] indicates discrete nodes.
        """
        mask = torch.zeros(self.num_nodes, 2, device=device)
        
        for node_id in self.continuous_nodes:
            mask[node_id, 0] = 1.0
        for node_id in self.discrete_nodes:
            mask[node_id, 1] = 1.0
            
        return mask
        
    def get_type_embeddings(self, device: torch.device) -> torch.Tensor:
        """Get learnable type embeddings."""
        if self._type_embeddings is None:
            # Initialize type embeddings: [2, embedding_dim]
            self._type_embeddings = torch.nn.Parameter(
                torch.randn(2, self.embedding_dim, device=device)
            )
        return self._type_embeddings.to(device)


@dataclass
class THEGData:
    """
    Complete temporal heterogeneous evolving graph data structure.
    
    This class encapsulates all the data needed for THEG processing,
    including node features, edge information, and temporal metadata.
    """
    # Node data
    node_features: torch.Tensor      # [B, T, N, F] - batch, time, nodes, features
    node_types: torch.Tensor         # [N] - node type indices
    
    # Edge data  
    edge_index: torch.Tensor         # [2, E] - edge connectivity
    edge_attr: torch.Tensor          # [E, edge_dim] - edge attributes
    edge_type: torch.Tensor          # [E] - edge type indices
    
    # Temporal data
    timestamps: torch.Tensor         # [B, T] - timestamps for each batch and time step
    
    # Optional metadata
    batch_size: int = field(init=False)
    num_time_steps: int = field(init=False) 
    num_nodes: int = field(init=False)
    num_features: int = field(init=False)
    
    def __post_init__(self):
        """Validate and compute metadata after initialization."""
        # Validate shapes
        if len(self.node_features.shape) != 4:
            raise ValueError(f"node_features must be 4D [B,T,N,F], got {self.node_features.shape}")
            
        B, T, N, F = self.node_features.shape
        self.batch_size = B
        self.num_time_steps = T
        self.num_nodes = N
        self.num_features = F
        
        # Validate node_types
        if self.node_types.shape != (N,):
            raise ValueError(f"node_types shape {self.node_types.shape} != ({N},)")
            
        # Validate edge data
        if len(self.edge_index.shape) != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must be [2, E], got {self.edge_index.shape}")
            
        E = self.edge_index.shape[1]
        if self.edge_attr.shape[0] != E:
            raise ValueError(f"edge_attr first dim {self.edge_attr.shape[0]} != num_edges {E}")
        if self.edge_type.shape != (E,):
            raise ValueError(f"edge_type shape {self.edge_type.shape} != ({E},)")
            
        # Validate timestamps
        if self.timestamps.shape != (B, T):
            raise ValueError(f"timestamps shape {self.timestamps.shape} != ({B}, {T})")
            
    def to(self, device: torch.device) -> 'THEGData':
        """Move all tensors to the specified device."""
        return THEGData(
            node_features=self.node_features.to(device),
            node_types=self.node_types.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            edge_type=self.edge_type.to(device),
            timestamps=self.timestamps.to(device)
        )


@dataclass
class ModelConfig:
    """
    Comprehensive configuration for the THeGraL-AD model.
    
    This dataclass contains all hyperparameters and settings needed
    to configure the enhanced model architecture, including all parameters
    for THEG construction, NCDE processing, dual attention, dual decoders,
    anomaly scoring, and KDE adaptive thresholding.
    """
    
    # ========== Core Architecture Parameters ==========
    input_dim: int
    hidden_dim: int
    num_layers: int = 3
    num_heads: int = 8
    
    # ========== Node Encoding Parameters ==========
    continuous_dim: int = field(default_factory=lambda: 64)
    discrete_dim: int = field(default_factory=lambda: 32)
    node_type_embedding_dim: int = 32
    
    # ========== THEG Constructor Parameters ==========
    # Temporal decay and gating (Formulas 2-3, 4-6)
    temporal_decay: float = 0.9
    gate_threshold: float = 0.5
    max_temporal_distance: int = 3
    num_edge_types: int = 3  # self_temporal, neighbor_temporal, spatial
    
    # Dynamic graph evolution
    enable_dynamic_evolution: bool = True
    evolution_frequency: int = 1
    edge_weight_decay: float = 0.95
    connectivity_threshold: float = 0.1
    
    # Edge attribute dimensions
    edge_attr_dim: int = field(default_factory=lambda: 32)
    edge_type_embedding_dim: int = field(default_factory=lambda: 16)
    
    # ========== NCDE Processor Parameters ==========
    # ODE solver configuration
    solver: str = 'dopri5'
    rtol: float = 1e-3
    atol: float = 1e-4
    ode_hidden_dim: int = field(default_factory=lambda: 64)
    
    # Interpolation settings
    interpolation_method: str = 'cubic'  # 'linear', 'cubic', 'neural'
    use_adaptive_control: bool = True
    temporal_context_dim: int = 32
    
    # Numerical stability
    gradient_clip_value: float = 1.0
    enable_checkpointing: bool = True
    checkpoint_segments: int = 4
    stability_threshold: float = 1e6
    nan_detection: bool = True
    
    # Fallback mechanisms
    enable_rnn_fallback: bool = True
    rnn_type: str = 'LSTM'  # 'LSTM', 'GRU'
    rnn_layers: int = 2
    
    # ========== Dual Attention Parameters ==========
    # Node-level attention
    attention_dropout: float = 0.1
    attention_temperature: float = 1.0
    use_positional_encoding: bool = True
    use_temporal_encoding: bool = True
    edge_type_specific_attention: bool = True
    
    # Semantic-level attention
    semantic_aggregation_method: str = 'attention'  # 'mean', 'attention', 'gated'
    cross_temporal_propagation: bool = True
    dynamic_weight_adjustment: bool = True
    
    # Attention fusion
    attention_fusion_strategy: str = 'learned_weighted'  # 'simple_average', 'learned_weighted', 'gated', 'attention'
    
    # ========== Dual Decoder Parameters ==========
    # General decoder settings
    decoder_layers: int = 2
    decoder_dropout: float = 0.1
    decoder_coordination: str = 'independent'  # 'independent', 'shared', 'attention'
    
    # Reconstruction decoder
    reconstruction_layers: int = 3
    reconstruction_dropout: float = 0.1
    multiscale_reconstruction: bool = True
    reconstruction_scales: List[int] = field(default_factory=lambda: [1, 2, 4])
    
    # Prediction decoder
    prediction_layers: int = 3
    prediction_dropout: float = 0.1
    prediction_horizon: int = 1
    use_attention_prediction: bool = True
    temporal_context_prediction: bool = True
    
    # Decoder coordination
    coordination_weight: float = 0.1
    adaptive_decoder_weighting: bool = True
    
    # ========== Anomaly Scoring Parameters ==========
    # Loss weights (Formulas 15-16)
    reconstruction_weight: float = 0.7
    prediction_weight: float = 0.3
    temporal_consistency_weight: float = 0.1
    
    # Multi-scale anomaly detection
    enable_multiscale_anomaly: bool = True
    anomaly_scale_factors: List[int] = field(default_factory=lambda: [1, 2, 4])
    
    # Temporal consistency
    temporal_window_size: int = 3
    consistency_threshold: float = 0.1
    
    # Adaptive weighting
    adaptive_anomaly_weighting: bool = True
    weight_adaptation_rate: float = 0.01
    
    # ========== KDE Adaptive Thresholder Parameters ==========
    # Bandwidth selection (Formulas 17-18)
    kde_bandwidth_method: str = 'scott'  # 'scott', 'silverman', 'adaptive'
    kde_kernel: str = 'gaussian'  # 'gaussian', 'tophat', 'epanechnikov'
    anomaly_percentile: float = 95.0
    
    # Adaptive thresholding
    adaptive_threshold_update: bool = True
    threshold_update_rate: float = 0.1
    min_samples_kde: int = 50
    
    # Multi-modal support
    enable_multimodal_kde: bool = False
    min_mode_separation: float = 0.1
    
    # ========== Training Parameters ==========
    l2_regularization: float = 1e-4
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 100
    early_stopping_patience: int = 10
    
    # ========== Performance Parameters ==========
    use_gradient_checkpointing: bool = True
    checkpoint_threshold: int = 1000000  # Memory threshold for checkpointing
    enable_mixed_precision: bool = False
    memory_efficient_attention: bool = True
    
    # Batch processing
    max_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    
    # ========== Validation and Monitoring ==========
    validation_split: float = 0.2
    monitor_gradient_norms: bool = True
    log_attention_weights: bool = False
    save_intermediate_results: bool = False
    
    # ========== Device and Precision ==========
    device: str = 'auto'  # 'auto', 'cpu', 'cuda', 'mps'
    dtype: str = 'float32'  # 'float32', 'float16', 'bfloat16'
    
    # ========== Reproducibility ==========
    random_seed: Optional[int] = 42
    deterministic: bool = True

    # ========== Chapter 3 Experimental Switches ==========
    use_homogeneous_graph: bool = False
    temporal_model_type: str = 'ncde'  # 'ncde' or 'tcn'
    tcn_kernel_size: int = 3
    tcn_layers: int = 2
    
    def __post_init__(self):
        """Validate configuration parameters."""
        # ========== Core Architecture Validation ==========
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {self.input_dim}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(f"hidden_dim {self.hidden_dim} must be divisible by num_heads {self.num_heads}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
            
        # ========== Node Encoding Validation ==========
        if self.continuous_dim <= 0:
            raise ValueError(f"continuous_dim must be positive, got {self.continuous_dim}")
        if self.discrete_dim <= 0:
            raise ValueError(f"discrete_dim must be positive, got {self.discrete_dim}")
        if self.node_type_embedding_dim <= 0:
            raise ValueError(f"node_type_embedding_dim must be positive, got {self.node_type_embedding_dim}")
            
        # ========== THEG Parameters Validation ==========
        if not 0.0 <= self.temporal_decay <= 1.0:
            raise ValueError(f"temporal_decay must be in [0,1], got {self.temporal_decay}")
        if not 0.0 <= self.gate_threshold <= 1.0:
            raise ValueError(f"gate_threshold must be in [0,1], got {self.gate_threshold}")
        if self.max_temporal_distance <= 0:
            raise ValueError(f"max_temporal_distance must be positive, got {self.max_temporal_distance}")
        if self.evolution_frequency <= 0:
            raise ValueError(f"evolution_frequency must be positive, got {self.evolution_frequency}")
        if not 0.0 <= self.edge_weight_decay <= 1.0:
            raise ValueError(f"edge_weight_decay must be in [0,1], got {self.edge_weight_decay}")
        if not 0.0 <= self.connectivity_threshold <= 1.0:
            raise ValueError(f"connectivity_threshold must be in [0,1], got {self.connectivity_threshold}")
            
        # ========== NCDE Parameters Validation ==========
        valid_solvers = ['dopri5', 'dopri8', 'adams', 'euler', 'midpoint', 'rk4']
        if self.solver not in valid_solvers:
            raise ValueError(f"solver must be one of {valid_solvers}, got {self.solver}")
        if self.rtol <= 0:
            raise ValueError(f"rtol must be positive, got {self.rtol}")
        if self.atol <= 0:
            raise ValueError(f"atol must be positive, got {self.atol}")
        if self.ode_hidden_dim <= 0:
            raise ValueError(f"ode_hidden_dim must be positive, got {self.ode_hidden_dim}")
            
        valid_interpolation = ['linear', 'cubic', 'neural']
        if self.interpolation_method not in valid_interpolation:
            raise ValueError(f"interpolation_method must be one of {valid_interpolation}, got {self.interpolation_method}")
        if self.gradient_clip_value <= 0:
            raise ValueError(f"gradient_clip_value must be positive, got {self.gradient_clip_value}")
        if self.checkpoint_segments <= 0:
            raise ValueError(f"checkpoint_segments must be positive, got {self.checkpoint_segments}")
        if self.stability_threshold <= 0:
            raise ValueError(f"stability_threshold must be positive, got {self.stability_threshold}")
            
        valid_rnn_types = ['LSTM', 'GRU']
        if self.rnn_type not in valid_rnn_types:
            raise ValueError(f"rnn_type must be one of {valid_rnn_types}, got {self.rnn_type}")
        if self.rnn_layers <= 0:
            raise ValueError(f"rnn_layers must be positive, got {self.rnn_layers}")
            
        # ========== Attention Parameters Validation ==========
        if not 0.0 <= self.attention_dropout <= 1.0:
            raise ValueError(f"attention_dropout must be in [0,1], got {self.attention_dropout}")
        if self.attention_temperature <= 0:
            raise ValueError(f"attention_temperature must be positive, got {self.attention_temperature}")

        valid_temporal_models = ['ncde', 'tcn']
        if self.temporal_model_type not in valid_temporal_models:
            raise ValueError(f"temporal_model_type must be one of {valid_temporal_models}, got {self.temporal_model_type}")
        if self.tcn_kernel_size <= 0:
            raise ValueError(f"tcn_kernel_size must be positive, got {self.tcn_kernel_size}")
        if self.tcn_layers <= 0:
            raise ValueError(f"tcn_layers must be positive, got {self.tcn_layers}")
            
        valid_semantic_methods = ['mean', 'attention', 'gated']
        if self.semantic_aggregation_method not in valid_semantic_methods:
            raise ValueError(f"semantic_aggregation_method must be one of {valid_semantic_methods}, got {self.semantic_aggregation_method}")
            
        valid_fusion_strategies = ['simple_average', 'learned_weighted', 'gated', 'attention']
        if self.attention_fusion_strategy not in valid_fusion_strategies:
            raise ValueError(f"attention_fusion_strategy must be one of {valid_fusion_strategies}, got {self.attention_fusion_strategy}")
            
        # ========== Decoder Parameters Validation ==========
        if self.decoder_layers <= 0:
            raise ValueError(f"decoder_layers must be positive, got {self.decoder_layers}")
        if not 0.0 <= self.decoder_dropout <= 1.0:
            raise ValueError(f"decoder_dropout must be in [0,1], got {self.decoder_dropout}")
            
        valid_coordination = ['independent', 'shared', 'attention']
        if self.decoder_coordination not in valid_coordination:
            raise ValueError(f"decoder_coordination must be one of {valid_coordination}, got {self.decoder_coordination}")
            
        if self.reconstruction_layers <= 0:
            raise ValueError(f"reconstruction_layers must be positive, got {self.reconstruction_layers}")
        if not 0.0 <= self.reconstruction_dropout <= 1.0:
            raise ValueError(f"reconstruction_dropout must be in [0,1], got {self.reconstruction_dropout}")
        if self.prediction_layers <= 0:
            raise ValueError(f"prediction_layers must be positive, got {self.prediction_layers}")
        if not 0.0 <= self.prediction_dropout <= 1.0:
            raise ValueError(f"prediction_dropout must be in [0,1], got {self.prediction_dropout}")
        if self.prediction_horizon <= 0:
            raise ValueError(f"prediction_horizon must be positive, got {self.prediction_horizon}")
            
        # ========== Anomaly Scoring Validation ==========
        if not 0.0 <= self.reconstruction_weight <= 1.0:
            raise ValueError(f"reconstruction_weight must be in [0,1], got {self.reconstruction_weight}")
        if not 0.0 <= self.prediction_weight <= 1.0:
            raise ValueError(f"prediction_weight must be in [0,1], got {self.prediction_weight}")
        if not 0.0 <= self.temporal_consistency_weight <= 1.0:
            raise ValueError(f"temporal_consistency_weight must be in [0,1], got {self.temporal_consistency_weight}")
        if not 0.0 <= self.coordination_weight <= 1.0:
            raise ValueError(f"coordination_weight must be in [0,1], got {self.coordination_weight}")
            
        # Check that weights sum to reasonable range
        total_weight = self.reconstruction_weight + self.prediction_weight
        if not 0.5 <= total_weight <= 2.0:
            raise ValueError(f"Sum of reconstruction_weight and prediction_weight should be in [0.5, 2.0], got {total_weight}")
            
        if self.temporal_window_size <= 0:
            raise ValueError(f"temporal_window_size must be positive, got {self.temporal_window_size}")
        if not 0.0 <= self.consistency_threshold <= 1.0:
            raise ValueError(f"consistency_threshold must be in [0,1], got {self.consistency_threshold}")
        if not 0.0 < self.weight_adaptation_rate <= 1.0:
            raise ValueError(f"weight_adaptation_rate must be in (0,1], got {self.weight_adaptation_rate}")
            
        # ========== KDE Parameters Validation ==========
        valid_bandwidth_methods = ['scott', 'silverman', 'adaptive']
        if self.kde_bandwidth_method not in valid_bandwidth_methods:
            raise ValueError(f"kde_bandwidth_method must be one of {valid_bandwidth_methods}, got {self.kde_bandwidth_method}")
            
        valid_kernels = ['gaussian', 'tophat', 'epanechnikov']
        if self.kde_kernel not in valid_kernels:
            raise ValueError(f"kde_kernel must be one of {valid_kernels}, got {self.kde_kernel}")
            
        if not 0.0 < self.anomaly_percentile < 100.0:
            raise ValueError(f"anomaly_percentile must be in (0,100), got {self.anomaly_percentile}")
        if not 0.0 < self.threshold_update_rate <= 1.0:
            raise ValueError(f"threshold_update_rate must be in (0,1], got {self.threshold_update_rate}")
        if self.min_samples_kde <= 0:
            raise ValueError(f"min_samples_kde must be positive, got {self.min_samples_kde}")
        if self.min_mode_separation <= 0:
            raise ValueError(f"min_mode_separation must be positive, got {self.min_mode_separation}")
            
        # ========== Training Parameters Validation ==========
        if self.l2_regularization < 0:
            raise ValueError(f"l2_regularization must be non-negative, got {self.l2_regularization}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be positive, got {self.max_epochs}")
        if self.early_stopping_patience <= 0:
            raise ValueError(f"early_stopping_patience must be positive, got {self.early_stopping_patience}")
            
        # ========== Performance Parameters Validation ==========
        if self.checkpoint_threshold <= 0:
            raise ValueError(f"checkpoint_threshold must be positive, got {self.checkpoint_threshold}")
        if self.max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {self.max_batch_size}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(f"gradient_accumulation_steps must be positive, got {self.gradient_accumulation_steps}")
            
        # ========== Validation and Monitoring ==========
        if not 0.0 < self.validation_split < 1.0:
            raise ValueError(f"validation_split must be in (0,1), got {self.validation_split}")
            
        # ========== Device and Precision Validation ==========
        valid_devices = ['auto', 'cpu', 'cuda', 'mps']
        if self.device not in valid_devices:
            raise ValueError(f"device must be one of {valid_devices}, got {self.device}")
            
        valid_dtypes = ['float32', 'float16', 'bfloat16']
        if self.dtype not in valid_dtypes:
            raise ValueError(f"dtype must be one of {valid_dtypes}, got {self.dtype}")
            
        # ========== List Parameters Validation ==========
        if len(self.reconstruction_scales) == 0:
            raise ValueError("reconstruction_scales cannot be empty")
        if any(scale <= 0 for scale in self.reconstruction_scales):
            raise ValueError("All reconstruction_scales must be positive")
            
        if len(self.anomaly_scale_factors) == 0:
            raise ValueError("anomaly_scale_factors cannot be empty")
        if any(scale <= 0 for scale in self.anomaly_scale_factors):
            raise ValueError("All anomaly_scale_factors must be positive")
            
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Dictionary representation of the configuration
        """
        config_dict = {}
        for field_info in self.__dataclass_fields__.values():
            value = getattr(self, field_info.name)
            
            # Handle special types
            if isinstance(value, (list, tuple)):
                config_dict[field_info.name] = list(value)
            elif hasattr(value, '__dict__'):
                # Handle nested objects
                config_dict[field_info.name] = str(value)
            else:
                config_dict[field_info.name] = value
                
        return config_dict
        
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """
        Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
            
        Returns:
            ModelConfig instance
        """
        # Filter out unknown parameters
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        
        return cls(**filtered_dict)
        
    def save_to_file(self, filepath: Union[str, Path]) -> None:
        """
        Save configuration to file (JSON or YAML based on extension).
        
        Args:
            filepath: Path to save the configuration file
        """
        filepath = Path(filepath)
        config_dict = self.to_dict()
        
        if filepath.suffix.lower() == '.json':
            with open(filepath, 'w') as f:
                json.dump(config_dict, f, indent=2, default=str)
        elif filepath.suffix.lower() in ['.yaml', '.yml']:
            with open(filepath, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}. Use .json, .yaml, or .yml")
            
    @classmethod
    def load_from_file(cls, filepath: Union[str, Path]) -> 'ModelConfig':
        """
        Load configuration from file (JSON or YAML).
        
        Args:
            filepath: Path to the configuration file
            
        Returns:
            ModelConfig instance loaded from file
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
            
        if filepath.suffix.lower() == '.json':
            with open(filepath, 'r') as f:
                config_dict = json.load(f)
        elif filepath.suffix.lower() in ['.yaml', '.yml']:
            with open(filepath, 'r') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}. Use .json, .yaml, or .yml")
            
        return cls.from_dict(config_dict)
        
    def merge_with_defaults(self, defaults: 'ModelConfig') -> 'ModelConfig':
        """
        Merge this configuration with default values.
        
        Args:
            defaults: Default configuration to merge with
            
        Returns:
            New ModelConfig with merged values
        """
        # Convert both configs to dictionaries
        current_dict = self.to_dict()
        defaults_dict = defaults.to_dict()
        
        # Merge dictionaries (current values take precedence)
        merged_dict = {**defaults_dict, **current_dict}
        
        return self.from_dict(merged_dict)
        
    def export_for_reproducibility(self, filepath: Union[str, Path]) -> None:
        """
        Export configuration with additional metadata for reproducibility.
        
        Args:
            filepath: Path to save the reproducibility file
        """
        import datetime
        import platform
        import sys
        
        filepath = Path(filepath)
        
        # Create reproducibility metadata
        metadata = {
            'timestamp': datetime.datetime.now().isoformat(),
            'python_version': sys.version,
            'platform': platform.platform(),
            'pytorch_version': torch.__version__ if hasattr(torch, '__version__') else 'unknown',
            'config': self.to_dict()
        }
        
        # Save as JSON with metadata
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
            
    @classmethod
    def create_default_config(cls, input_dim: int, hidden_dim: int = 128) -> 'ModelConfig':
        """
        Create a default configuration for general use.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (default: 128)
            
        Returns:
            Default ModelConfig instance
        """
        return cls(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=3,
            num_heads=8
        )
        
    @classmethod
    def create_high_performance_config(cls, input_dim: int, hidden_dim: int = 256) -> 'ModelConfig':
        """
        Create a high-performance configuration for large datasets.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (default: 256)
            
        Returns:
            High-performance ModelConfig instance
        """
        config = cls.create_default_config(input_dim, hidden_dim)
        
        # High-performance settings
        config.num_layers = 4
        config.num_heads = 16
        config.decoder_layers = 3
        config.reconstruction_layers = 4
        config.prediction_layers = 4
        config.ode_hidden_dim = hidden_dim * 2
        config.enable_mixed_precision = True
        config.memory_efficient_attention = True
        config.checkpoint_segments = 8
        config.max_batch_size = 128
        
        # Enhanced anomaly detection
        config.enable_multiscale_anomaly = True
        config.anomaly_scale_factors = [1, 2, 4, 8]
        config.enable_multimodal_kde = True
        
        return config
        
    @classmethod
    def create_memory_efficient_config(cls, input_dim: int, hidden_dim: int = 64) -> 'ModelConfig':
        """
        Create a memory-efficient configuration for resource-constrained environments.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (default: 64)
            
        Returns:
            Memory-efficient ModelConfig instance
        """
        config = cls.create_default_config(input_dim, hidden_dim)
        
        # Memory-efficient settings
        config.num_layers = 2
        config.num_heads = 4
        config.decoder_layers = 2
        config.reconstruction_layers = 2
        config.prediction_layers = 2
        config.ode_hidden_dim = hidden_dim
        config.continuous_dim = 32
        config.discrete_dim = 16
        config.node_type_embedding_dim = 16
        config.edge_attr_dim = 16
        config.edge_type_embedding_dim = 8
        config.temporal_context_dim = 16
        
        # Disable memory-intensive features
        config.enable_dynamic_evolution = False
        config.enable_checkpointing = True
        config.checkpoint_segments = 2
        config.multiscale_reconstruction = False
        config.enable_multiscale_anomaly = False
        config.use_gradient_checkpointing = True
        config.max_batch_size = 16
        config.gradient_accumulation_steps = 4
        
        return config
        
    @classmethod
    def create_research_config(cls, input_dim: int, hidden_dim: int = 128) -> 'ModelConfig':
        """
        Create a research configuration matching paper settings.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension (default: 128)
            
        Returns:
            Research ModelConfig instance matching paper specifications
        """
        config = cls.create_default_config(input_dim, hidden_dim)
        
        # Paper-specific settings
        config.temporal_decay = 0.9  # Lambda in formulas 2-3
        config.gate_threshold = 0.5  # Gate factor g in formulas
        config.reconstruction_weight = 0.7  # Formula 16 weights
        config.prediction_weight = 0.3
        config.temporal_consistency_weight = 0.1
        
        # NCDE settings from paper
        config.solver = 'dopri5'
        config.rtol = 1e-3
        config.atol = 1e-4
        config.interpolation_method = 'cubic'
        config.use_adaptive_control = True
        
        # Attention settings
        config.attention_fusion_strategy = 'learned_weighted'
        config.edge_type_specific_attention = True
        config.cross_temporal_propagation = True
        
        # KDE settings (formulas 17-18)
        config.kde_bandwidth_method = 'scott'
        config.anomaly_percentile = 95.0
        config.adaptive_threshold_update = True
        
        # Enable all paper features
        config.enable_dynamic_evolution = True
        config.multiscale_reconstruction = True
        config.enable_multiscale_anomaly = True
        config.adaptive_anomaly_weighting = True
        
        return config
        
    def validate_compatibility(self, data: THEGData) -> None:
        """Validate that this configuration is compatible with the given data."""
        if self.input_dim != data.num_features:
            raise ValueError(
                f"Config input_dim {self.input_dim} != data num_features {data.num_features}"
            )
