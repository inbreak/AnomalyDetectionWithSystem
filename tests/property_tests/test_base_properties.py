"""
Base property tests for core data structures and interfaces.

This module contains property-based tests that validate the fundamental
data structures and abstract base classes work correctly.
"""

import pytest
import torch
import numpy as np
from hypothesis import given, settings, assume, strategies as st
from hypothesis.extra.numpy import arrays

from models.core.data_structures import (
    NodeInfo, TemporalEdge, THEGData, ModelConfig, NodeTypeRegistry,
    NodeType, EdgeType
)
from models.core.base_classes import ComponentRegistry

from .strategies import (
    node_info_strategy, temporal_edge_strategy, theg_data_strategy,
    model_config_strategy, assume_valid_tensor_shapes
)


class TestNodeInfoProperties:
    """Property tests for NodeInfo data structure."""
    
    @given(node_info_strategy())
    @settings(max_examples=100)
    def test_node_info_creation_and_validation(self, node_info):
        """
        Property: NodeInfo instances should be created successfully with valid parameters
        and maintain their properties after creation.
        """
        # Test that all properties are preserved
        assert node_info.node_id >= 0
        assert node_info.node_type in [NodeType.CONTINUOUS, NodeType.DISCRETE]
        assert node_info.feature_dim > 0
        assert 0.0 <= node_info.temporal_weight <= 1.0
        
        # Test that the object is hashable and comparable
        node_info_copy = NodeInfo(
            node_id=node_info.node_id,
            node_type=node_info.node_type,
            feature_dim=node_info.feature_dim,
            temporal_weight=node_info.temporal_weight
        )
        assert node_info == node_info_copy
    
    @given(st.integers(max_value=-1), st.sampled_from([NodeType.CONTINUOUS, NodeType.DISCRETE]),
           st.integers(min_value=1), st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
    @settings(max_examples=50)
    def test_node_info_invalid_node_id(self, invalid_id, node_type, feature_dim, temporal_weight):
        """Property: NodeInfo should reject negative node IDs."""
        with pytest.raises(ValueError, match="node_id must be non-negative"):
            NodeInfo(
                node_id=invalid_id,
                node_type=node_type,
                feature_dim=feature_dim,
                temporal_weight=temporal_weight
            )
    
    @given(st.integers(min_value=0), st.sampled_from([NodeType.CONTINUOUS, NodeType.DISCRETE]),
           st.integers(max_value=0), st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
    @settings(max_examples=50)
    def test_node_info_invalid_feature_dim(self, node_id, node_type, invalid_dim, temporal_weight):
        """Property: NodeInfo should reject non-positive feature dimensions."""
        with pytest.raises(ValueError, match="feature_dim must be positive"):
            NodeInfo(
                node_id=node_id,
                node_type=node_type,
                feature_dim=invalid_dim,
                temporal_weight=temporal_weight
            )


class TestTemporalEdgeProperties:
    """Property tests for TemporalEdge data structure."""
    
    @given(temporal_edge_strategy())
    @settings(max_examples=100)
    def test_temporal_edge_creation_and_validation(self, edge):
        """
        Property: TemporalEdge instances should be created successfully with valid parameters
        and maintain their properties after creation.
        """
        assert edge.source >= 0
        assert edge.target >= 0
        assert edge.edge_type in [EdgeType.SELF_TEMPORAL, EdgeType.NEIGHBOR_TEMPORAL, EdgeType.SPATIAL]
        assert 0.0 <= edge.decay_factor <= 1.0
        assert edge.timestamp >= 0.0
        
        # Test edge properties
        if edge.edge_type == EdgeType.SELF_TEMPORAL:
            # Self-temporal edges should connect a node to itself
            # (This is a logical constraint, not enforced by the data structure)
            pass
    
    @given(st.integers(max_value=-1), st.integers(min_value=0),
           st.sampled_from([EdgeType.SELF_TEMPORAL, EdgeType.NEIGHBOR_TEMPORAL, EdgeType.SPATIAL]),
           st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
           st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
           st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    @settings(max_examples=50)
    def test_temporal_edge_invalid_source(self, invalid_source, target, edge_type, weight, timestamp, decay):
        """Property: TemporalEdge should reject negative source node IDs."""
        with pytest.raises(ValueError, match="Source and target node IDs must be non-negative"):
            TemporalEdge(
                source=invalid_source,
                target=target,
                edge_type=edge_type,
                weight=weight,
                timestamp=timestamp,
                decay_factor=decay
            )


class TestNodeTypeRegistryProperties:
    """Property tests for NodeTypeRegistry."""
    
    @given(st.integers(min_value=1, max_value=50), st.integers(min_value=8, max_value=64))
    @settings(max_examples=100)
    def test_registry_creation_and_basic_operations(self, num_nodes, embedding_dim):
        """
        Property: NodeTypeRegistry should handle node registration and type queries correctly.
        """
        registry = NodeTypeRegistry(num_nodes, embedding_dim)
        
        assert registry.num_nodes == num_nodes
        assert registry.embedding_dim == embedding_dim
        assert len(registry.continuous_nodes) == 0
        assert len(registry.discrete_nodes) == 0
        
        # Register some nodes
        for i in range(min(num_nodes, 10)):
            node_type = NodeType.CONTINUOUS if i % 2 == 0 else NodeType.DISCRETE
            registry.register_node(i, node_type)
            
            # Verify registration
            assert registry.get_node_type(i) == node_type
            
        # Check type lists
        expected_continuous = [i for i in range(min(num_nodes, 10)) if i % 2 == 0]
        expected_discrete = [i for i in range(min(num_nodes, 10)) if i % 2 == 1]
        
        assert set(registry.continuous_nodes) == set(expected_continuous)
        assert set(registry.discrete_nodes) == set(expected_discrete)
    
    @given(st.integers(min_value=1, max_value=20))
    @settings(max_examples=50)
    def test_registry_type_mask_generation(self, num_nodes):
        """
        Property: NodeTypeRegistry should generate correct type masks.
        """
        registry = NodeTypeRegistry(num_nodes)
        
        # Register nodes with known pattern
        for i in range(num_nodes):
            node_type = NodeType.CONTINUOUS if i < num_nodes // 2 else NodeType.DISCRETE
            registry.register_node(i, node_type)
        
        # Generate type mask
        device = torch.device('cpu')
        mask = registry.get_type_mask(device)
        
        assert mask.shape == (num_nodes, 2)
        assert mask.dtype == torch.float32
        
        # Verify mask correctness
        for i in range(num_nodes):
            if i < num_nodes // 2:
                assert mask[i, 0] == 1.0  # Continuous
                assert mask[i, 1] == 0.0
            else:
                assert mask[i, 0] == 0.0
                assert mask[i, 1] == 1.0  # Discrete


class TestTHEGDataProperties:
    """Property tests for THEGData structure."""
    
    @given(theg_data_strategy())
    @settings(max_examples=100)
    def test_theg_data_creation_and_validation(self, theg_data):
        """
        Property: THEGData should be created successfully with consistent dimensions
        and provide correct metadata.
        """
        assume_valid_tensor_shapes(
            theg_data.node_features, theg_data.node_types,
            theg_data.edge_index, theg_data.edge_attr, theg_data.edge_type,
            theg_data.timestamps
        )
        
        # Check computed metadata
        B, T, N, F = theg_data.node_features.shape
        assert theg_data.batch_size == B
        assert theg_data.num_time_steps == T
        assert theg_data.num_nodes == N
        assert theg_data.num_features == F
        
        # Check dimension consistency
        assert theg_data.node_types.shape == (N,)
        assert theg_data.timestamps.shape == (B, T)
        
        # Check edge data consistency
        E = theg_data.edge_index.shape[1]
        assert theg_data.edge_attr.shape[0] == E
        assert theg_data.edge_type.shape == (E,)
        
        # Test device movement
        if torch.cuda.is_available():
            device = torch.device('cuda')
            theg_data_gpu = theg_data.to(device)
            assert theg_data_gpu.node_features.device.type == device.type
            assert theg_data_gpu.timestamps.device.type == device.type


class TestModelConfigProperties:
    """Property tests for ModelConfig."""
    
    @given(model_config_strategy())
    @settings(max_examples=100)
    def test_model_config_creation_and_validation(self, config):
        """
        Property: ModelConfig should be created with valid parameters and
        maintain consistency constraints.
        """
        # Check basic constraints
        assert config.input_dim > 0
        assert config.hidden_dim > 0
        assert config.hidden_dim % config.num_heads == 0
        assert 0.0 <= config.temporal_decay <= 1.0
        assert 0.0 <= config.gate_threshold <= 1.0
        assert 0.0 < config.anomaly_percentile < 100.0
        
        # Test serialization
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        
        # Test deserialization
        config_restored = ModelConfig.from_dict(config_dict)
        assert config_restored.input_dim == config.input_dim
        assert config_restored.hidden_dim == config.hidden_dim
        assert config_restored.temporal_decay == config.temporal_decay
    
    @given(theg_data_strategy())
    @settings(max_examples=50)
    def test_config_data_compatibility_validation(self, theg_data):
        """
        Property: ModelConfig should correctly validate compatibility with THEGData.
        """
        assume_valid_tensor_shapes(theg_data.node_features)
        
        # Create compatible config
        compatible_config = ModelConfig(
            input_dim=theg_data.num_features,
            hidden_dim=64,
            num_heads=8
        )
        
        # Should not raise exception
        compatible_config.validate_compatibility(theg_data)
        
        # Create incompatible config
        incompatible_config = ModelConfig(
            input_dim=theg_data.num_features + 10,  # Wrong dimension
            hidden_dim=64,
            num_heads=8
        )
        
        # Should raise exception
        with pytest.raises(ValueError, match="Config input_dim .* != data num_features"):
            incompatible_config.validate_compatibility(theg_data)


class TestComponentRegistryProperties:
    """Property tests for ComponentRegistry."""
    
    def test_component_registry_basic_operations(self):
        """
        Property: ComponentRegistry should handle component registration and retrieval correctly.
        """
        registry = ComponentRegistry()
        
        # Initially empty
        components = registry.list_components()
        for component_list in components.values():
            assert len(component_list) == 0
        
        # Test registration validation (should fail with non-conforming classes)
        class InvalidEncoder:
            pass
        
        with pytest.raises(ValueError, match="must inherit from"):
            registry.register_encoder("invalid", InvalidEncoder)
        
        # Test retrieval of non-existent component
        with pytest.raises(ValueError, match="not registered"):
            registry.get_encoder("nonexistent")


# Integration property tests
class TestDataStructureIntegration:
    """Property tests for data structure interactions."""
    
    @given(theg_data_strategy(), model_config_strategy())
    @settings(max_examples=50)
    def test_config_theg_data_integration(self, theg_data, config):
        """
        Property: When ModelConfig and THEGData are compatible, they should work together
        without dimension mismatches.
        """
        assume_valid_tensor_shapes(theg_data.node_features)
        
        # Make config compatible with data
        compatible_config = ModelConfig(
            input_dim=theg_data.num_features,
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            temporal_decay=config.temporal_decay,
            gate_threshold=config.gate_threshold
        )
        
        # Should validate successfully
        compatible_config.validate_compatibility(theg_data)
        
        # Test that we can create a registry for this data
        registry = NodeTypeRegistry(theg_data.num_nodes)
        
        # Register nodes based on the data's node types
        for i in range(theg_data.num_nodes):
            node_type = NodeType.CONTINUOUS if theg_data.node_types[i] == 0 else NodeType.DISCRETE
            registry.register_node(i, node_type)
        
        # Generate type mask
        type_mask = registry.get_type_mask(theg_data.node_features.device)
        assert type_mask.shape == (theg_data.num_nodes, 2)