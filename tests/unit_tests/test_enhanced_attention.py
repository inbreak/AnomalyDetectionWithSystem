"""
Unit tests for enhanced attention mechanisms.

This module tests the paper-compliant node-level attention and dual attention
mechanisms with THEG edge type compatibility.
"""

import pytest
import torch
import numpy as np
from models.core.data_structures import ModelConfig, EdgeType
from models.enhanced.attention import (
    NodeLevelAttention, 
    SemanticLevelAttention,
    DualAttentionModule,
    PositionalEncoding,
    TemporalEncoding
)


@pytest.fixture
def config():
    """Create test configuration."""
    return ModelConfig(
        input_dim=64,
        hidden_dim=128,
        num_layers=2,
        num_heads=8,
        temporal_decay=0.9,
        gate_threshold=0.5,
        max_temporal_distance=3,
        attention_dropout=0.1
    )


@pytest.fixture
def sample_data():
    """Create sample test data."""
    batch_size = 2
    num_time_steps = 3
    num_nodes = 5
    hidden_dim = 128
    
    # Node embeddings
    x = torch.randn(batch_size * num_time_steps * num_nodes, hidden_dim)
    
    # Simple edge structure
    edge_indices = []
    edge_types = []
    
    # Add some edges of each type
    for i in range(10):
        edge_indices.append([i, (i + 1) % 30])
        edge_types.append(EdgeType.SPATIAL.value)
    
    for i in range(5):
        edge_indices.append([i, i + 15])
        edge_types.append(EdgeType.SELF_TEMPORAL.value)
    
    for i in range(3):
        edge_indices.append([i, i + 20])
        edge_types.append(EdgeType.NEIGHBOR_TEMPORAL.value)
    
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    edge_attr = torch.randn(len(edge_types), hidden_dim // 2)
    
    timestamps = torch.arange(num_time_steps, dtype=torch.float).unsqueeze(0).expand(batch_size, -1)
    
    return x, edge_index, edge_attr, edge_type, batch_size, num_time_steps, num_nodes, timestamps


class TestNodeLevelAttention:
    """Test cases for NodeLevelAttention."""
    
    def test_initialization(self, config):
        """Test proper initialization."""
        attention = NodeLevelAttention(config)
        
        assert attention.hidden_dim == config.hidden_dim
        assert attention.num_heads == config.num_heads
        assert attention.head_dim == config.hidden_dim // config.num_heads
        
    def test_forward_pass(self, config, sample_data):
        """Test forward pass with sample data."""
        x, edge_index, edge_attr, edge_type, batch_size, num_time_steps, num_nodes, timestamps = sample_data
        
        attention = NodeLevelAttention(config)
        output = attention(x, edge_index, edge_attr, edge_type, 
                          batch_size, num_time_steps, num_nodes, timestamps)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        
    def test_edge_type_compatibility(self, config):
        """Test compatibility with all THEG edge types."""
        attention = NodeLevelAttention(config)
        
        num_nodes = 10
        x = torch.randn(num_nodes, config.hidden_dim)
        
        for edge_type_val in [EdgeType.SELF_TEMPORAL.value, 
                             EdgeType.NEIGHBOR_TEMPORAL.value, 
                             EdgeType.SPATIAL.value]:
            edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
            edge_attr = torch.randn(3, config.hidden_dim // 2)
            edge_type = torch.full((3,), edge_type_val, dtype=torch.long)
            
            output = attention(x, edge_index, edge_attr, edge_type)
            
            assert output.shape == x.shape
            assert not torch.isnan(output).any()
            
    def test_attention_weights_extraction(self, config):
        """Test attention weights extraction."""
        attention = NodeLevelAttention(config)
        
        num_nodes = 5
        x = torch.randn(num_nodes, config.hidden_dim)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        edge_attr = torch.randn(3, config.hidden_dim // 2)
        edge_type = torch.tensor([EdgeType.SPATIAL.value] * 3, dtype=torch.long)
        
        weights = attention.get_attention_weights(x, edge_index, edge_attr, edge_type)
        
        assert isinstance(weights, dict)
        assert len(weights) > 0
        
        for edge_type_name, weight_tensor in weights.items():
            assert isinstance(weight_tensor, torch.Tensor)
            assert weight_tensor.shape[1] == config.num_heads


class TestSemanticLevelAttention:
    """Test cases for SemanticLevelAttention."""
    
    def test_initialization(self, config):
        """Test proper initialization."""
        attention = SemanticLevelAttention(config)
        
        assert attention.hidden_dim == config.hidden_dim
        assert attention.num_edge_types == len(EdgeType)
        
    def test_forward_pass(self, config, sample_data):
        """Test forward pass with sample data."""
        x, edge_index, edge_attr, edge_type, batch_size, num_time_steps, num_nodes, timestamps = sample_data
        
        attention = SemanticLevelAttention(config)
        output = attention(x, edge_index, edge_attr, edge_type,
                          batch_size, num_time_steps, num_nodes)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        
    def test_edge_type_distribution(self, config):
        """Test edge type distribution computation."""
        attention = SemanticLevelAttention(config)
        
        edge_type = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long)
        distribution = attention.compute_edge_type_distribution(edge_type)
        
        assert distribution.shape == (len(EdgeType),)
        assert torch.allclose(distribution.sum(), torch.tensor(1.0))
        
    def test_attention_weights_extraction(self, config, sample_data):
        """Test attention weights extraction."""
        x, edge_index, edge_attr, edge_type, _, _, _, _ = sample_data
        x_single = x[:10]  # Single time step
        
        attention = SemanticLevelAttention(config)
        weights = attention.get_attention_weights(x_single, edge_type)
        
        assert isinstance(weights, dict)
        assert 'semantic_attention_weights' in weights
        assert 'edge_type_distribution' in weights


class TestDualAttentionModule:
    """Test cases for DualAttentionModule."""
    
    def test_initialization(self, config):
        """Test proper initialization."""
        dual_attention = DualAttentionModule(config)
        
        assert hasattr(dual_attention, 'node_attention')
        assert hasattr(dual_attention, 'semantic_attention')
        assert hasattr(dual_attention, 'attention_fusion')
        
    def test_forward_pass(self, config, sample_data):
        """Test forward pass with sample data."""
        x, edge_index, edge_attr, edge_type, batch_size, num_time_steps, num_nodes, timestamps = sample_data
        
        dual_attention = DualAttentionModule(config)
        output = dual_attention(x, edge_index, edge_attr, edge_type,
                               batch_size, num_time_steps, num_nodes, timestamps)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        
    def test_attention_statistics(self, config, sample_data):
        """Test attention statistics extraction."""
        x, edge_index, edge_attr, edge_type, _, _, _, _ = sample_data
        x_single = x[:10]  # Single time step
        edge_mask = edge_index[1] < 10
        edge_index_single = edge_index[:, edge_mask]
        edge_attr_single = edge_attr[edge_mask]
        edge_type_single = edge_type[edge_mask]
        
        dual_attention = DualAttentionModule(config)
        stats = dual_attention.get_attention_statistics(
            x_single, edge_index_single, edge_attr_single, edge_type_single
        )
        
        assert isinstance(stats, dict)
        assert 'node_attention_weights' in stats
        assert 'semantic_attention_weights' in stats
        assert 'attention_balance' in stats
        assert 'edge_type_distribution' in stats


class TestPositionalEncoding:
    """Test cases for PositionalEncoding."""
    
    def test_initialization(self):
        """Test proper initialization."""
        d_model = 128
        max_len = 1000
        
        pe = PositionalEncoding(d_model, max_len)
        
        assert pe.d_model == d_model
        assert pe.pe.shape == (1, max_len, d_model)
        
    def test_forward_pass(self):
        """Test forward pass."""
        d_model = 128
        seq_len = 50
        batch_size = 4
        
        pe = PositionalEncoding(d_model)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = pe(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestTemporalEncoding:
    """Test cases for TemporalEncoding."""
    
    def test_initialization(self):
        """Test proper initialization."""
        d_model = 128
        temporal_decay = 0.9
        
        te = TemporalEncoding(d_model, temporal_decay)
        
        assert te.d_model == d_model
        assert te.temporal_decay == temporal_decay
        
    def test_forward_pass_without_timestamps(self):
        """Test forward pass without timestamps."""
        d_model = 128
        num_nodes = 20
        
        te = TemporalEncoding(d_model)
        x = torch.randn(num_nodes, d_model)
        
        output = te(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
        
    def test_forward_pass_with_timestamps(self):
        """Test forward pass with timestamps."""
        d_model = 128
        num_nodes = 20
        
        te = TemporalEncoding(d_model)
        x = torch.randn(num_nodes, d_model)
        timestamps = torch.arange(4, dtype=torch.float).unsqueeze(0).expand(2, -1)  # [2, 4]
        
        output = te(x, timestamps)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestEdgeTypeSpecificProcessing:
    """Test edge type-specific processing capabilities."""
    
    def test_different_edge_types_produce_different_outputs(self, config):
        """Test that different edge types produce different attention outputs."""
        attention = NodeLevelAttention(config)
        
        num_nodes = 5
        x = torch.randn(num_nodes, config.hidden_dim)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        edge_attr = torch.randn(3, config.hidden_dim // 2)
        
        outputs = {}
        
        for edge_type_val, edge_type_name in [
            (EdgeType.SELF_TEMPORAL.value, 'self_temporal'),
            (EdgeType.NEIGHBOR_TEMPORAL.value, 'neighbor_temporal'),
            (EdgeType.SPATIAL.value, 'spatial')
        ]:
            edge_type = torch.full((3,), edge_type_val, dtype=torch.long)
            output = attention(x, edge_index, edge_attr, edge_type)
            outputs[edge_type_name] = output
        
        # Check that outputs are different for different edge types
        for i, (name1, out1) in enumerate(outputs.items()):
            for j, (name2, out2) in enumerate(outputs.items()):
                if i != j:
                    # Outputs should be different (not identical)
                    assert not torch.allclose(out1, out2, atol=1e-6)
                    
    def test_multi_head_attention_consistency(self, config):
        """Test that multi-head attention produces consistent results."""
        attention = NodeLevelAttention(config)
        attention.eval()  # Set to evaluation mode to disable dropout
        
        num_nodes = 8
        x = torch.randn(num_nodes, config.hidden_dim)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_attr = torch.randn(4, config.hidden_dim // 2)
        edge_type = torch.tensor([EdgeType.SPATIAL.value] * 4, dtype=torch.long)
        
        # Run multiple times to check consistency
        with torch.no_grad():  # Disable gradients for deterministic behavior
            output1 = attention(x, edge_index, edge_attr, edge_type)
            output2 = attention(x, edge_index, edge_attr, edge_type)
        
        # Should be identical (deterministic) when in eval mode
        assert torch.allclose(output1, output2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])