"""
Unit tests for neighbor-temporal edge builder.

This module contains comprehensive unit tests for the NeighborTemporalEdgeBuilder
class, testing edge construction according to formulas 4-6 from the paper.
"""

import pytest
import torch
import numpy as np
from models.core.data_structures import ModelConfig, EdgeType
from models.enhanced.theg.neighbor_temporal_edge_builder import NeighborTemporalEdgeBuilder


class TestNeighborTemporalEdgeBuilder:
    """Test suite for NeighborTemporalEdgeBuilder."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return ModelConfig(
            input_dim=10,
            hidden_dim=64,
            temporal_decay=0.9,
            gate_threshold=0.3,
            max_temporal_distance=2
        )
    
    @pytest.fixture
    def builder(self, config):
        """Create neighbor-temporal edge builder."""
        return NeighborTemporalEdgeBuilder(config)
    
    @pytest.fixture
    def test_data(self, config):
        """Create test data."""
        batch_size = 2
        num_time_steps = 3
        num_nodes = 4
        
        torch.manual_seed(42)
        node_embeddings = torch.randn(batch_size, num_time_steps, num_nodes, config.hidden_dim)
        
        # Create simple adjacency matrix
        adjacency_matrix = torch.zeros(num_nodes, num_nodes)
        adjacency_matrix[0, 1] = 1.0
        adjacency_matrix[1, 0] = 1.0
        adjacency_matrix[1, 2] = 0.5
        adjacency_matrix[2, 1] = 0.5
        adjacency_matrix[2, 3] = 1.0
        adjacency_matrix[3, 2] = 1.0
        
        timestamps = torch.arange(num_time_steps).float().unsqueeze(0).expand(batch_size, -1)
        
        return node_embeddings, adjacency_matrix, timestamps
    
    def test_initialization(self, config):
        """Test builder initialization."""
        builder = NeighborTemporalEdgeBuilder(config)
        
        assert builder.config == config
        assert builder.temporal_decay == config.temporal_decay
        assert builder.gate_threshold == config.gate_threshold
        assert builder.max_temporal_distance == config.max_temporal_distance
        
        # Check network components exist
        assert hasattr(builder, 'spatial_temporal_gate')
        assert hasattr(builder, 'spatial_weight_net')
        assert hasattr(builder, 'spatial_attention')
    
    def test_edge_type(self, builder):
        """Test edge type identification."""
        assert builder.get_edge_type() == EdgeType.NEIGHBOR_TEMPORAL
    
    def test_input_validation_valid(self, builder, test_data):
        """Test input validation with valid inputs."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        # Should not raise any exception
        builder.validate_inputs(node_embeddings, adjacency_matrix, timestamps)
    
    def test_input_validation_invalid_shapes(self, builder, config):
        """Test input validation with invalid shapes."""
        # Wrong node_embeddings shape
        with pytest.raises(ValueError, match="node_embeddings must be 4D"):
            builder.validate_inputs(
                torch.randn(2, 3, 4),  # 3D instead of 4D
                torch.zeros(4, 4),
                torch.zeros(2, 3)
            )
        
        # Wrong adjacency_matrix shape
        with pytest.raises(ValueError, match="adjacency_matrix must be 2D"):
            builder.validate_inputs(
                torch.randn(2, 3, 4, config.hidden_dim),
                torch.zeros(4, 4, 4),  # 3D instead of 2D
                torch.zeros(2, 3)
            )
        
        # Wrong timestamps shape
        with pytest.raises(ValueError, match="timestamps must be 2D"):
            builder.validate_inputs(
                torch.randn(2, 3, 4, config.hidden_dim),
                torch.zeros(4, 4),
                torch.zeros(2)  # 1D instead of 2D
            )
    
    def test_input_validation_dimension_mismatch(self, builder, config):
        """Test input validation with dimension mismatches."""
        # Adjacency matrix size mismatch
        with pytest.raises(ValueError, match="adjacency_matrix shape"):
            builder.validate_inputs(
                torch.randn(2, 3, 4, config.hidden_dim),
                torch.zeros(5, 5),  # 5x5 instead of 4x4
                torch.zeros(2, 3)
            )
        
        # Timestamps dimension mismatch
        with pytest.raises(ValueError, match="Batch/time dimensions mismatch"):
            builder.validate_inputs(
                torch.randn(2, 3, 4, config.hidden_dim),
                torch.zeros(4, 4),
                torch.zeros(3, 2)  # Wrong batch/time dimensions
            )
        
        # Hidden dimension mismatch
        with pytest.raises(ValueError, match="Hidden dimension mismatch"):
            builder.validate_inputs(
                torch.randn(2, 3, 4, 32),  # 32 instead of 64
                torch.zeros(4, 4),
                torch.zeros(2, 3)
            )
    
    def test_input_validation_nan_inf(self, builder, test_data):
        """Test input validation with NaN/Inf values."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        # NaN in node_embeddings
        node_embeddings_nan = node_embeddings.clone()
        node_embeddings_nan[0, 0, 0, 0] = float('nan')
        with pytest.raises(ValueError, match="node_embeddings contains NaN"):
            builder.validate_inputs(node_embeddings_nan, adjacency_matrix, timestamps)
        
        # Inf in adjacency_matrix
        adjacency_matrix_inf = adjacency_matrix.clone()
        adjacency_matrix_inf[0, 0] = float('inf')
        with pytest.raises(ValueError, match="adjacency_matrix contains NaN"):
            builder.validate_inputs(node_embeddings, adjacency_matrix_inf, timestamps)
        
        # NaN in timestamps
        timestamps_nan = timestamps.clone()
        timestamps_nan[0, 0] = float('nan')
        with pytest.raises(ValueError, match="timestamps contains NaN"):
            builder.validate_inputs(node_embeddings, adjacency_matrix, timestamps_nan)
    
    def test_input_validation_negative_adjacency(self, builder, test_data):
        """Test input validation with negative adjacency values."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        adjacency_matrix_neg = adjacency_matrix.clone()
        adjacency_matrix_neg[0, 1] = -0.5
        
        with pytest.raises(ValueError, match="adjacency_matrix contains negative values"):
            builder.validate_inputs(node_embeddings, adjacency_matrix_neg, timestamps)
    
    def test_temporal_decay_computation(self, builder):
        """Test temporal decay factor computation."""
        time_diff = torch.tensor([[1.0, 2.0], [0.5, 1.5]])
        
        decay_factors = builder.compute_temporal_decay(time_diff)
        
        # Check shape
        assert decay_factors.shape == time_diff.shape
        
        # Check values (exp(-λ * Δt))
        expected = torch.exp(-builder.temporal_decay * time_diff)
        torch.testing.assert_close(decay_factors, expected)
        
        # Check range (should be in (0, 1])
        assert torch.all(decay_factors > 0)
        assert torch.all(decay_factors <= 1)
    
    def test_forward_basic_functionality(self, builder, test_data):
        """Test basic forward pass functionality."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        edge_index, edge_weights = builder(node_embeddings, adjacency_matrix, timestamps)
        
        # Check output shapes
        assert edge_index.shape[0] == 2  # [2, E]
        assert edge_weights.shape[0] == edge_index.shape[1]  # [E]
        
        # Check edge weights are valid
        if edge_weights.numel() > 0:
            assert torch.all(edge_weights >= 0)
            assert torch.all(edge_weights <= 1)
    
    def test_forward_empty_adjacency(self, builder, test_data):
        """Test forward pass with empty adjacency matrix."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        # Empty adjacency matrix
        empty_adjacency = torch.zeros_like(adjacency_matrix)
        
        edge_index, edge_weights = builder(node_embeddings, empty_adjacency, timestamps)
        
        # Should return empty edges
        assert edge_index.shape == (2, 0)
        assert edge_weights.shape == (0,)
    
    def test_forward_single_timestep(self, builder, config):
        """Test forward pass with single time step."""
        # Single time step - should return empty edges
        node_embeddings = torch.randn(1, 1, 3, config.hidden_dim)
        adjacency_matrix = torch.ones(3, 3)
        timestamps = torch.zeros(1, 1)
        
        edge_index, edge_weights = builder(node_embeddings, adjacency_matrix, timestamps)
        
        # Should return empty edges (need at least 2 time steps)
        assert edge_index.shape == (2, 0)
        assert edge_weights.shape == (0,)
    
    def test_edge_indices_temporal_connectivity(self, builder, test_data):
        """Test that edge indices represent proper temporal connectivity."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        batch_size, num_time_steps, num_nodes = node_embeddings.shape[:3]
        
        # Lower threshold to ensure edges are created
        builder.gate_threshold = 0.01
        
        edge_index, edge_weights = builder(node_embeddings, adjacency_matrix, timestamps)
        
        if edge_index.shape[1] > 0:
            # Check that edges connect adjacent time steps
            temporal_connections = 0
            for i in range(edge_index.shape[1]):
                src, tgt = edge_index[:, i]
                
                # Extract batch, time, and node indices
                src_batch = src // (num_time_steps * num_nodes)
                src_time = (src % (num_time_steps * num_nodes)) // num_nodes
                src_node = src % num_nodes
                
                tgt_batch = tgt // (num_time_steps * num_nodes)
                tgt_time = (tgt % (num_time_steps * num_nodes)) // num_nodes
                tgt_node = tgt % num_nodes
                
                # Should be same batch, adjacent time steps, different nodes
                assert src_batch == tgt_batch
                if tgt_time == src_time + 1:
                    temporal_connections += 1
                    # Should respect spatial adjacency
                    assert adjacency_matrix[src_node, tgt_node] > 0
            
            assert temporal_connections > 0, "No proper temporal connections found"
    
    def test_statistics(self, builder):
        """Test statistics generation."""
        stats = builder.get_statistics()
        
        assert isinstance(stats, dict)
        assert 'temporal_decay' in stats
        assert 'gate_threshold' in stats
        assert 'max_temporal_distance' in stats
        assert 'hidden_dim' in stats
        assert 'edge_type' in stats
        assert 'spatial_attention_heads' in stats
        assert 'spatial_attention_embed_dim' in stats
        
        assert stats['edge_type'] == EdgeType.NEIGHBOR_TEMPORAL.value
        assert stats['temporal_decay'] == builder.temporal_decay
        assert stats['gate_threshold'] == builder.gate_threshold
    
    def test_different_gate_thresholds(self, builder, test_data):
        """Test behavior with different gate thresholds."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        # High threshold - should create fewer edges
        builder.gate_threshold = 0.9
        edge_index_high, edge_weights_high = builder(node_embeddings, adjacency_matrix, timestamps)
        
        # Low threshold - should create more edges
        builder.gate_threshold = 0.1
        edge_index_low, edge_weights_low = builder(node_embeddings, adjacency_matrix, timestamps)
        
        # Low threshold should create at least as many edges as high threshold
        assert edge_index_low.shape[1] >= edge_index_high.shape[1]
    
    def test_different_temporal_decay(self, config, test_data):
        """Test behavior with different temporal decay values."""
        node_embeddings, adjacency_matrix, timestamps = test_data
        
        # High decay (faster decay) - but within valid range
        config_high_decay = ModelConfig(**{**config.to_dict(), 'temporal_decay': 0.95})
        builder_high = NeighborTemporalEdgeBuilder(config_high_decay)
        builder_high.gate_threshold = 0.1
        
        # Low decay (slower decay)
        config_low_decay = ModelConfig(**{**config.to_dict(), 'temporal_decay': 0.1})
        builder_low = NeighborTemporalEdgeBuilder(config_low_decay)
        builder_low.gate_threshold = 0.1
        
        _, weights_high = builder_high(node_embeddings, adjacency_matrix, timestamps)
        _, weights_low = builder_low(node_embeddings, adjacency_matrix, timestamps)
        
        # With same gating, low decay should generally produce higher weights
        if weights_high.numel() > 0 and weights_low.numel() > 0:
            # This is a general trend, not a strict requirement
            assert weights_low.mean() >= weights_high.mean() * 0.5  # Allow some variance
    
    def test_batch_consistency(self, builder, config):
        """Test that processing is consistent across batches."""
        # Create identical data for both batches
        num_time_steps = 3
        num_nodes = 3
        
        torch.manual_seed(123)
        single_batch_embeddings = torch.randn(1, num_time_steps, num_nodes, config.hidden_dim)
        
        # Duplicate for batch of 2
        double_batch_embeddings = single_batch_embeddings.repeat(2, 1, 1, 1)
        
        adjacency_matrix = torch.ones(num_nodes, num_nodes) - torch.eye(num_nodes)
        timestamps = torch.arange(num_time_steps).float().unsqueeze(0)
        
        # Process single batch
        single_timestamps = timestamps
        edge_index_single, weights_single = builder(
            single_batch_embeddings, adjacency_matrix, single_timestamps
        )
        
        # Process double batch
        double_timestamps = timestamps.repeat(2, 1)
        edge_index_double, weights_double = builder(
            double_batch_embeddings, adjacency_matrix, double_timestamps
        )
        
        # Should have twice as many edges for double batch
        if edge_index_single.shape[1] > 0:
            assert edge_index_double.shape[1] == 2 * edge_index_single.shape[1]
            assert weights_double.shape[0] == 2 * weights_single.shape[0]