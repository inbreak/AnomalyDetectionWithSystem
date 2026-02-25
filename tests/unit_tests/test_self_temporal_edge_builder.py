"""
Unit tests for Self-Temporal Edge Builder.

This module tests the self-temporal edge construction according to 
formulas 2-3 from the paper, including edge cases and error conditions.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

from models.core.data_structures import ModelConfig, EdgeType
from models.enhanced.theg.self_temporal_edge_builder import SelfTemporalEdgeBuilder


class TestSelfTemporalEdgeBuilder:
    """Test suite for SelfTemporalEdgeBuilder."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return ModelConfig(
            input_dim=10,
            hidden_dim=64,
            temporal_decay=0.9,
            gate_threshold=0.5,
            max_temporal_distance=3
        )
    
    @pytest.fixture
    def edge_builder(self, config):
        """Create edge builder instance."""
        return SelfTemporalEdgeBuilder(config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample test data."""
        B, T, N, D = 2, 4, 3, 64
        
        # Create node embeddings
        node_embeddings = torch.randn(B, T, N, D)
        
        # Create timestamps (increasing)
        timestamps = torch.tensor([
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.5, 3.0, 4.5]
        ])
        
        return node_embeddings, timestamps
    
    def test_initialization(self, config):
        """Test proper initialization of edge builder."""
        builder = SelfTemporalEdgeBuilder(config)
        
        assert builder.temporal_decay == config.temporal_decay
        assert builder.gate_threshold == config.gate_threshold
        assert builder.max_temporal_distance == config.max_temporal_distance
        assert isinstance(builder.gate_projection, nn.Linear)
        assert isinstance(builder.temporal_weight_net, nn.Sequential)
    
    def test_temporal_decay_computation(self, edge_builder):
        """Test temporal decay factor computation."""
        # Test with known time differences
        time_diff = torch.tensor([[1.0, 2.0], [0.5, 1.5]])
        
        decay_factors = edge_builder.compute_temporal_decay(time_diff)
        
        # Check shape
        assert decay_factors.shape == (2, 2)
        
        # Check values (should be exp(-lambda * time_diff))
        expected = torch.exp(-edge_builder.temporal_decay * time_diff)
        torch.testing.assert_close(decay_factors, expected)
        
        # Check that all values are in (0, 1]
        assert torch.all(decay_factors > 0)
        assert torch.all(decay_factors <= 1)
    
    def test_gating_factor_computation(self, edge_builder):
        """Test gating factor computation."""
        B, T_minus_1, N, D = 2, 3, 4, 64
        
        source_embeddings = torch.randn(B, T_minus_1, N, D)
        target_embeddings = torch.randn(B, T_minus_1, N, D)
        
        gate_factors = edge_builder.compute_gating_factor(source_embeddings, target_embeddings)
        
        # Check shape
        assert gate_factors.shape == (B, T_minus_1, N)
        
        # Check that all values are in [0, 1] (sigmoid output)
        assert torch.all(gate_factors >= 0)
        assert torch.all(gate_factors <= 1)
    
    def test_temporal_weights_computation(self, edge_builder):
        """Test temporal weight computation."""
        B, T_minus_1, N, D = 2, 3, 4, 64
        
        source_embeddings = torch.randn(B, T_minus_1, N, D)
        target_embeddings = torch.randn(B, T_minus_1, N, D)
        time_diff = torch.tensor([[1.0, 2.0, 1.5], [0.5, 1.0, 2.5]])
        
        temporal_weights = edge_builder.compute_temporal_weights(
            source_embeddings, target_embeddings, time_diff
        )
        
        # Check shape
        assert temporal_weights.shape == (B, T_minus_1, N)
        
        # Check that all values are in [0, 1] (sigmoid output from network)
        assert torch.all(temporal_weights >= 0)
        assert torch.all(temporal_weights <= 1)
    
    def test_edge_indices_construction(self, edge_builder):
        """Test edge indices construction."""
        B, T, N = 2, 4, 3
        
        # Create valid mask (all edges valid)
        valid_mask = torch.ones(B, T - 1, N, dtype=torch.bool)
        
        edge_index = edge_builder.build_edge_indices(B, T, N, valid_mask)
        
        # Check shape
        expected_num_edges = B * (T - 1) * N
        assert edge_index.shape == (2, expected_num_edges)
        
        # Check that all indices are valid
        max_node_idx = B * T * N - 1
        assert torch.all(edge_index >= 0)
        assert torch.all(edge_index <= max_node_idx)
        
        # Check that edges connect adjacent time steps
        for i in range(edge_index.shape[1]):
            src_idx = edge_index[0, i].item()
            tgt_idx = edge_index[1, i].item()
            
            # Extract batch, time, and node indices
            src_b = src_idx // (T * N)
            src_t = (src_idx % (T * N)) // N
            src_n = src_idx % N
            
            tgt_b = tgt_idx // (T * N)
            tgt_t = (tgt_idx % (T * N)) // N
            tgt_n = tgt_idx % N
            
            # Should be same batch and node, adjacent time steps
            assert src_b == tgt_b
            assert src_n == tgt_n
            assert tgt_t == src_t + 1
    
    def test_forward_pass_basic(self, edge_builder, sample_data):
        """Test basic forward pass."""
        node_embeddings, timestamps = sample_data
        
        edge_index, edge_weights = edge_builder(node_embeddings, timestamps)
        
        # Check that we get valid outputs
        assert edge_index.shape[0] == 2  # [2, E]
        assert edge_weights.shape[0] == edge_index.shape[1]  # [E]
        
        # Check that weights are non-negative
        assert torch.all(edge_weights >= 0)
    
    def test_forward_pass_single_timestep(self, edge_builder):
        """Test forward pass with single time step (should return empty)."""
        B, T, N, D = 2, 1, 3, 64
        
        node_embeddings = torch.randn(B, T, N, D)
        timestamps = torch.tensor([[0.0], [0.0]])
        
        edge_index, edge_weights = edge_builder(node_embeddings, timestamps)
        
        # Should return empty tensors
        assert edge_index.shape == (2, 0)
        assert edge_weights.shape == (0,)
    
    def test_forward_pass_with_gating(self, edge_builder):
        """Test forward pass with gating threshold."""
        B, T, N, D = 1, 3, 2, 64
        
        # Create embeddings that should result in low gating factors
        node_embeddings = torch.zeros(B, T, N, D)
        timestamps = torch.tensor([[0.0, 1.0, 2.0]])
        
        edge_index, edge_weights = edge_builder(node_embeddings, timestamps)
        
        # With zero embeddings, gating factors might be low
        # The exact behavior depends on network initialization
        assert edge_index.shape[0] == 2
        assert edge_weights.shape[0] == edge_index.shape[1]
    
    def test_input_validation(self, edge_builder):
        """Test input validation."""
        # Test invalid node embeddings shape
        with pytest.raises(ValueError, match="node_embeddings must be 4D"):
            edge_builder.validate_inputs(torch.randn(2, 3), torch.randn(2, 3))
        
        # Test invalid timestamps shape
        with pytest.raises(ValueError, match="timestamps must be 2D"):
            edge_builder.validate_inputs(torch.randn(2, 3, 4, 64), torch.randn(2))
        
        # Test dimension mismatch
        with pytest.raises(ValueError, match="Batch/time dimensions mismatch"):
            edge_builder.validate_inputs(torch.randn(2, 3, 4, 64), torch.randn(3, 3))
        
        # Test hidden dimension mismatch
        with pytest.raises(ValueError, match="Hidden dimension mismatch"):
            edge_builder.validate_inputs(torch.randn(2, 3, 4, 32), torch.randn(2, 3))
        
        # Test NaN values
        node_embeddings = torch.randn(2, 3, 4, 64)
        node_embeddings[0, 0, 0, 0] = float('nan')
        with pytest.raises(ValueError, match="node_embeddings contains NaN"):
            edge_builder.validate_inputs(node_embeddings, torch.randn(2, 3))
        
        # Test non-decreasing timestamps
        timestamps = torch.tensor([[0.0, 2.0, 1.0], [0.0, 1.0, 2.0]])  # First batch not ordered
        with pytest.raises(ValueError, match="Timestamps not non-decreasing"):
            edge_builder.validate_inputs(torch.randn(2, 3, 4, 64), timestamps)
    
    def test_edge_type(self, edge_builder):
        """Test edge type identification."""
        edge_type = edge_builder.get_edge_type()
        assert edge_type == EdgeType.SELF_TEMPORAL
    
    def test_statistics(self, edge_builder):
        """Test statistics retrieval."""
        stats = edge_builder.get_statistics()
        
        assert 'temporal_decay' in stats
        assert 'gate_threshold' in stats
        assert 'max_temporal_distance' in stats
        assert 'hidden_dim' in stats
        assert 'edge_type' in stats
        
        assert stats['temporal_decay'] == edge_builder.temporal_decay
        assert stats['gate_threshold'] == edge_builder.gate_threshold
        assert stats['edge_type'] == EdgeType.SELF_TEMPORAL.value
    
    def test_deterministic_behavior(self, edge_builder, sample_data):
        """Test that forward pass is deterministic given same inputs."""
        node_embeddings, timestamps = sample_data
        
        # Set model to eval mode to ensure deterministic behavior
        edge_builder.eval()
        
        # Run forward pass twice
        with torch.no_grad():
            edge_index1, edge_weights1 = edge_builder(node_embeddings, timestamps)
            edge_index2, edge_weights2 = edge_builder(node_embeddings, timestamps)
        
        # Results should be identical
        torch.testing.assert_close(edge_index1, edge_index2)
        torch.testing.assert_close(edge_weights1, edge_weights2)
    
    def test_gradient_flow(self, edge_builder, sample_data):
        """Test that gradients flow properly through the model."""
        node_embeddings, timestamps = sample_data
        node_embeddings.requires_grad_(True)
        
        edge_index, edge_weights = edge_builder(node_embeddings, timestamps)
        
        # Create a simple loss
        if edge_weights.numel() > 0:
            loss = edge_weights.sum()
            loss.backward()
            
            # Check that gradients exist
            assert node_embeddings.grad is not None
            assert not torch.all(node_embeddings.grad == 0)
    
    def test_different_time_intervals(self, edge_builder):
        """Test with different time intervals."""
        B, T, N, D = 1, 4, 2, 64
        
        node_embeddings = torch.randn(B, T, N, D)
        
        # Test with uniform intervals
        timestamps_uniform = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
        edge_index1, edge_weights1 = edge_builder(node_embeddings, timestamps_uniform)
        
        # Test with non-uniform intervals
        timestamps_nonuniform = torch.tensor([[0.0, 0.5, 2.0, 5.0]])
        edge_index2, edge_weights2 = edge_builder(node_embeddings, timestamps_nonuniform)
        
        # Should have same number of edges (same structure)
        assert edge_index1.shape == edge_index2.shape
        assert edge_weights1.shape == edge_weights2.shape
        
        # But different weights due to different time intervals
        if edge_weights1.numel() > 0:
            # Weights should be different (unless by coincidence)
            assert not torch.allclose(edge_weights1, edge_weights2, atol=1e-6)


class TestSelfTemporalEdgeBuilderIntegration:
    """Integration tests for self-temporal edge builder."""
    
    def test_integration_with_theg_constructor(self):
        """Test integration with THEG constructor."""
        from models.enhanced.theg.theg_constructor import THEGConstructor
        
        config = ModelConfig(
            input_dim=10,
            hidden_dim=64,
            temporal_decay=0.9,
            gate_threshold=0.3
        )
        
        constructor = THEGConstructor(config)
        
        # Test data
        B, T, N, D = 2, 3, 4, 64
        node_embeddings = torch.randn(B, T, N, D)
        adjacency_matrix = torch.eye(N)  # Identity matrix
        timestamps = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.5, 3.0]])
        
        # Should work without errors
        edge_index, edge_attr, edge_type = constructor(node_embeddings, adjacency_matrix, timestamps)
        
        # Check outputs
        assert edge_index.shape[0] == 2
        assert edge_attr.shape[0] == edge_index.shape[1]
        assert edge_type.shape[0] == edge_index.shape[1]
    
    def test_memory_efficiency(self):
        """Test memory efficiency with larger graphs."""
        config = ModelConfig(
            input_dim=50,
            hidden_dim=128,
            temporal_decay=0.8,
            gate_threshold=0.4
        )
        
        edge_builder = SelfTemporalEdgeBuilder(config)
        
        # Larger test case
        B, T, N, D = 4, 10, 50, 128
        node_embeddings = torch.randn(B, T, N, D)
        timestamps = torch.linspace(0, 9, T).unsqueeze(0).expand(B, -1)
        
        # Should handle larger graphs without memory issues
        edge_index, edge_weights = edge_builder(node_embeddings, timestamps)
        
        # Verify reasonable output size
        max_possible_edges = B * (T - 1) * N
        assert edge_index.shape[1] <= max_possible_edges
        assert edge_weights.shape[0] == edge_index.shape[1]


if __name__ == "__main__":
    pytest.main([__file__])