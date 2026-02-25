"""
Unit tests for core data structures.

This module contains unit tests that validate specific examples and
edge cases for the core data structures.
"""

import pytest
import torch
import numpy as np

from models.core.data_structures import (
    NodeInfo, TemporalEdge, THEGData, ModelConfig, NodeTypeRegistry,
    NodeType, EdgeType
)


class TestNodeInfo:
    """Unit tests for NodeInfo data structure."""
    
    def test_valid_node_info_creation(self):
        """Test creating NodeInfo with valid parameters."""
        node = NodeInfo(
            node_id=5,
            node_type=NodeType.CONTINUOUS,
            feature_dim=32,
            temporal_weight=0.8
        )
        
        assert node.node_id == 5
        assert node.node_type == NodeType.CONTINUOUS
        assert node.feature_dim == 32
        assert node.temporal_weight == 0.8
    
    def test_node_info_default_temporal_weight(self):
        """Test NodeInfo with default temporal weight."""
        node = NodeInfo(
            node_id=0,
            node_type=NodeType.DISCRETE,
            feature_dim=16
        )
        
        assert node.temporal_weight == 1.0
    
    def test_node_info_invalid_parameters(self):
        """Test NodeInfo validation with invalid parameters."""
        # Negative node_id
        with pytest.raises(ValueError, match="node_id must be non-negative"):
            NodeInfo(node_id=-1, node_type=NodeType.CONTINUOUS, feature_dim=10)
        
        # Zero feature_dim
        with pytest.raises(ValueError, match="feature_dim must be positive"):
            NodeInfo(node_id=0, node_type=NodeType.CONTINUOUS, feature_dim=0)
        
        # Invalid temporal_weight
        with pytest.raises(ValueError, match="temporal_weight must be in"):
            NodeInfo(node_id=0, node_type=NodeType.CONTINUOUS, feature_dim=10, temporal_weight=1.5)


class TestTemporalEdge:
    """Unit tests for TemporalEdge data structure."""
    
    def test_valid_temporal_edge_creation(self):
        """Test creating TemporalEdge with valid parameters."""
        edge = TemporalEdge(
            source=0,
            target=1,
            edge_type=EdgeType.NEIGHBOR_TEMPORAL,
            weight=0.7,
            timestamp=10.5,
            decay_factor=0.9
        )
        
        assert edge.source == 0
        assert edge.target == 1
        assert edge.edge_type == EdgeType.NEIGHBOR_TEMPORAL
        assert edge.weight == 0.7
        assert edge.timestamp == 10.5
        assert edge.decay_factor == 0.9
    
    def test_temporal_edge_default_decay(self):
        """Test TemporalEdge with default decay factor."""
        edge = TemporalEdge(
            source=0,
            target=0,
            edge_type=EdgeType.SELF_TEMPORAL,
            weight=1.0,
            timestamp=5.0
        )
        
        assert edge.decay_factor == 0.9
    
    def test_temporal_edge_invalid_parameters(self):
        """Test TemporalEdge validation with invalid parameters."""
        # Negative source
        with pytest.raises(ValueError, match="Source and target node IDs must be non-negative"):
            TemporalEdge(
                source=-1, target=0, edge_type=EdgeType.SPATIAL,
                weight=1.0, timestamp=0.0
            )
        
        # Invalid decay factor
        with pytest.raises(ValueError, match="decay_factor must be in"):
            TemporalEdge(
                source=0, target=1, edge_type=EdgeType.SPATIAL,
                weight=1.0, timestamp=0.0, decay_factor=1.5
            )


class TestNodeTypeRegistry:
    """Unit tests for NodeTypeRegistry."""
    
    def test_registry_initialization(self):
        """Test NodeTypeRegistry initialization."""
        registry = NodeTypeRegistry(num_nodes=10, embedding_dim=32)
        
        assert registry.num_nodes == 10
        assert registry.embedding_dim == 32
        assert len(registry.continuous_nodes) == 0
        assert len(registry.discrete_nodes) == 0
    
    def test_node_registration(self):
        """Test registering nodes with types."""
        registry = NodeTypeRegistry(num_nodes=5)
        
        # Register continuous node
        registry.register_node(0, NodeType.CONTINUOUS)
        assert 0 in registry.continuous_nodes
        assert registry.get_node_type(0) == NodeType.CONTINUOUS
        
        # Register discrete node
        registry.register_node(1, NodeType.DISCRETE)
        assert 1 in registry.discrete_nodes
        assert registry.get_node_type(1) == NodeType.DISCRETE
    
    def test_registry_invalid_operations(self):
        """Test invalid operations on NodeTypeRegistry."""
        registry = NodeTypeRegistry(num_nodes=3)
        
        # Register node out of range
        with pytest.raises(ValueError, match="node_id .* out of range"):
            registry.register_node(5, NodeType.CONTINUOUS)
        
        # Query unregistered node
        with pytest.raises(ValueError, match="Node .* not registered"):
            registry.get_node_type(0)
    
    def test_type_mask_generation(self):
        """Test type mask generation."""
        registry = NodeTypeRegistry(num_nodes=4)
        
        # Register mixed types
        registry.register_node(0, NodeType.CONTINUOUS)
        registry.register_node(1, NodeType.DISCRETE)
        registry.register_node(2, NodeType.CONTINUOUS)
        registry.register_node(3, NodeType.DISCRETE)
        
        # Generate mask
        device = torch.device('cpu')
        mask = registry.get_type_mask(device)
        
        assert mask.shape == (4, 2)
        assert mask[0, 0] == 1.0 and mask[0, 1] == 0.0  # Continuous
        assert mask[1, 0] == 0.0 and mask[1, 1] == 1.0  # Discrete
        assert mask[2, 0] == 1.0 and mask[2, 1] == 0.0  # Continuous
        assert mask[3, 0] == 0.0 and mask[3, 1] == 1.0  # Discrete


class TestTHEGData:
    """Unit tests for THEGData structure."""
    
    def test_valid_theg_data_creation(self):
        """Test creating THEGData with valid tensors."""
        # Create test data
        B, T, N, F = 2, 3, 4, 5
        node_features = torch.randn(B, T, N, F)
        node_types = torch.randint(0, 2, (N,))
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        edge_attr = torch.randn(3, 4)
        edge_type = torch.randint(0, 3, (3,))
        timestamps = torch.arange(T).float().unsqueeze(0).expand(B, -1)
        
        # Create THEGData
        theg_data = THEGData(
            node_features=node_features,
            node_types=node_types,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_type=edge_type,
            timestamps=timestamps
        )
        
        # Check metadata
        assert theg_data.batch_size == B
        assert theg_data.num_time_steps == T
        assert theg_data.num_nodes == N
        assert theg_data.num_features == F
    
    def test_theg_data_invalid_shapes(self):
        """Test THEGData validation with invalid tensor shapes."""
        # Wrong node_features shape
        with pytest.raises(ValueError, match="node_features must be 4D"):
            THEGData(
                node_features=torch.randn(2, 3),  # Wrong shape
                node_types=torch.randint(0, 2, (4,)),
                edge_index=torch.zeros(2, 0, dtype=torch.long),
                edge_attr=torch.zeros(0, 4),
                edge_type=torch.zeros(0, dtype=torch.long),
                timestamps=torch.zeros(2, 3)
            )
    
    def test_theg_data_device_movement(self):
        """Test moving THEGData to different devices."""
        # Create test data
        B, T, N, F = 1, 2, 3, 4
        theg_data = THEGData(
            node_features=torch.randn(B, T, N, F),
            node_types=torch.randint(0, 2, (N,)),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_attr=torch.zeros(0, 4),
            edge_type=torch.zeros(0, dtype=torch.long),
            timestamps=torch.arange(T).float().unsqueeze(0)
        )
        
        # Test CPU movement (should work)
        cpu_data = theg_data.to(torch.device('cpu'))
        assert cpu_data.node_features.device == torch.device('cpu')
        
        # Test GPU movement (if available)
        if torch.cuda.is_available():
            gpu_data = theg_data.to(torch.device('cuda'))
            assert gpu_data.node_features.device.type == 'cuda'


class TestModelConfig:
    """Unit tests for ModelConfig."""
    
    def test_valid_model_config_creation(self):
        """Test creating ModelConfig with valid parameters."""
        config = ModelConfig(
            input_dim=64,
            hidden_dim=128,
            num_heads=8,
            temporal_decay=0.9,
            gate_threshold=0.5
        )
        
        assert config.input_dim == 64
        assert config.hidden_dim == 128
        assert config.num_heads == 8
        assert config.temporal_decay == 0.9
        assert config.gate_threshold == 0.5
    
    def test_model_config_invalid_parameters(self):
        """Test ModelConfig validation with invalid parameters."""
        # Invalid input_dim
        with pytest.raises(ValueError, match="input_dim must be positive"):
            ModelConfig(input_dim=0, hidden_dim=64, num_heads=8)
        
        # Hidden_dim not divisible by num_heads
        with pytest.raises(ValueError, match="hidden_dim .* must be divisible by num_heads"):
            ModelConfig(input_dim=32, hidden_dim=65, num_heads=8)
        
        # Invalid temporal_decay
        with pytest.raises(ValueError, match="temporal_decay must be in"):
            ModelConfig(input_dim=32, hidden_dim=64, num_heads=8, temporal_decay=1.5)
        
        # Invalid solver
        with pytest.raises(ValueError, match="solver must be one of"):
            ModelConfig(input_dim=32, hidden_dim=64, num_heads=8, solver="invalid")
    
    def test_model_config_serialization(self):
        """Test ModelConfig serialization and deserialization."""
        config = ModelConfig(
            input_dim=32,
            hidden_dim=64,
            num_heads=4,
            temporal_decay=0.8,
            solver='euler'
        )
        
        # Serialize
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        assert config_dict['input_dim'] == 32
        assert config_dict['hidden_dim'] == 64
        
        # Deserialize
        restored_config = ModelConfig.from_dict(config_dict)
        assert restored_config.input_dim == config.input_dim
        assert restored_config.hidden_dim == config.hidden_dim
        assert restored_config.temporal_decay == config.temporal_decay
        assert restored_config.solver == config.solver
    
    def test_config_compatibility_validation(self):
        """Test ModelConfig compatibility validation with THEGData."""
        # Create test data
        theg_data = THEGData(
            node_features=torch.randn(1, 2, 3, 16),  # F=16
            node_types=torch.randint(0, 2, (3,)),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_attr=torch.zeros(0, 4),
            edge_type=torch.zeros(0, dtype=torch.long),
            timestamps=torch.arange(2).float().unsqueeze(0)
        )
        
        # Compatible config
        compatible_config = ModelConfig(input_dim=16, hidden_dim=32, num_heads=4)
        compatible_config.validate_compatibility(theg_data)  # Should not raise
        
        # Incompatible config
        incompatible_config = ModelConfig(input_dim=32, hidden_dim=32, num_heads=4)
        with pytest.raises(ValueError, match="Config input_dim .* != data num_features"):
            incompatible_config.validate_compatibility(theg_data)