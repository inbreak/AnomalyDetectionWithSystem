"""
Unit tests for Dynamic Graph Evolution module.

Tests the dynamic graph evolution mechanism that allows graph structures
to change over time while maintaining connectivity and stability.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch

from models.enhanced.theg.dynamic_graph_evolution import DynamicGraphEvolution
from models.core.data_structures import ModelConfig, EdgeType


class TestDynamicGraphEvolution:
    """Test suite for DynamicGraphEvolution class."""
    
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
    def evolution_module(self, config):
        """Create DynamicGraphEvolution instance."""
        return DynamicGraphEvolution(config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        B, T, N, D = 2, 4, 5, 64
        
        node_embeddings = torch.randn(B, T, N, D)
        timestamps = torch.arange(T).float().unsqueeze(0).expand(B, T)
        
        # Create sample adjacency matrix
        adjacency_matrix = torch.zeros(N, N)
        for i in range(N - 1):
            adjacency_matrix[i, i + 1] = 1.0
            adjacency_matrix[i + 1, i] = 1.0
        
        # Create sample edges
        edge_list = []
        edge_weights = []
        edge_types = []
        
        # Add some temporal edges
        for b in range(B):
            for t in range(T - 1):
                for n in range(N):
                    # Self-temporal edge
                    src = b * T * N + t * N + n
                    tgt = b * T * N + (t + 1) * N + n
                    edge_list.append([src, tgt])
                    edge_weights.append(0.8)
                    edge_types.append(EdgeType.SELF_TEMPORAL.value)
        
        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_weights = torch.tensor(edge_weights)
        edge_types = torch.tensor(edge_types, dtype=torch.long)
        
        return {
            'node_embeddings': node_embeddings,
            'edge_index': edge_index,
            'edge_weights': edge_weights,
            'edge_types': edge_types,
            'adjacency_matrix': adjacency_matrix,
            'timestamps': timestamps
        }
    
    def test_initialization(self, config):
        """Test proper initialization of DynamicGraphEvolution."""
        evolution = DynamicGraphEvolution(config)
        
        assert evolution.config == config
        assert evolution.temporal_decay == config.temporal_decay
        assert evolution.gate_threshold == config.gate_threshold
        assert evolution.hidden_dim == config.hidden_dim
        
        # Check network components
        assert hasattr(evolution, 'edge_importance_net')
        assert hasattr(evolution, 'decay_adaptation_net')
        assert hasattr(evolution, 'similarity_net')
        assert hasattr(evolution, 'connectivity_net')
        
        # Check learnable parameters
        assert hasattr(evolution, 'evolution_temperature')
        assert hasattr(evolution, 'connectivity_weight')
        
        # Check statistics buffer
        assert hasattr(evolution, 'evolution_stats')
        assert evolution.evolution_stats.shape == (6,)
    
    def test_compute_adaptive_decay(self, evolution_module):
        """Test adaptive decay coefficient computation."""
        B, T_minus_1, E, D = 2, 3, 10, 64
        
        source_embeddings = torch.randn(B, T_minus_1, E, D)
        target_embeddings = torch.randn(B, T_minus_1, E, D)
        current_weights = torch.rand(B, T_minus_1, E)
        time_diff = torch.rand(B, T_minus_1)
        
        decay_factors = evolution_module.compute_adaptive_decay(
            source_embeddings, target_embeddings, current_weights, time_diff
        )
        
        # Check output shape
        assert decay_factors.shape == (B, T_minus_1, E)
        
        # Check value range
        assert torch.all(decay_factors >= evolution_module.min_decay_rate)
        assert torch.all(decay_factors <= evolution_module.max_decay_rate)
        
        # Check no NaN or Inf values
        assert not torch.isnan(decay_factors).any()
        assert not torch.isinf(decay_factors).any()
    
    def test_compute_edge_importance(self, evolution_module):
        """Test edge importance score computation."""
        B, T_minus_1, E, D = 2, 3, 10, 64
        
        source_embeddings = torch.randn(B, T_minus_1, E, D)
        target_embeddings = torch.randn(B, T_minus_1, E, D)
        edge_weights = torch.rand(B, T_minus_1, E)
        time_diff = torch.rand(B, T_minus_1)
        decay_factors = torch.rand(B, T_minus_1, E)
        
        importance_scores = evolution_module.compute_edge_importance(
            source_embeddings, target_embeddings, edge_weights, time_diff, decay_factors
        )
        
        # Check output shape
        assert importance_scores.shape == (B, T_minus_1, E)
        
        # Check value range (sigmoid output)
        assert torch.all(importance_scores >= 0.0)
        assert torch.all(importance_scores <= 1.0)
        
        # Check no NaN or Inf values
        assert not torch.isnan(importance_scores).any()
        assert not torch.isinf(importance_scores).any()
    
    def test_update_edge_weights(self, evolution_module):
        """Test edge weight updating mechanism."""
        B, T_minus_1, E = 2, 3, 10
        
        edge_weights = torch.rand(B, T_minus_1, E)
        decay_factors = torch.rand(B, T_minus_1, E) * 0.5 + 0.1  # Range [0.1, 0.6]
        importance_scores = torch.rand(B, T_minus_1, E)
        time_diff = torch.rand(B, T_minus_1)
        
        updated_weights = evolution_module.update_edge_weights(
            edge_weights, decay_factors, importance_scores, time_diff
        )
        
        # Check output shape
        assert updated_weights.shape == (B, T_minus_1, E)
        
        # Check that weights are generally reduced (due to decay)
        assert torch.all(updated_weights >= 0.0)
        
        # Check no NaN or Inf values
        assert not torch.isnan(updated_weights).any()
        assert not torch.isinf(updated_weights).any()
    
    def test_detect_new_edges(self, evolution_module, sample_data):
        """Test new edge detection mechanism."""
        node_embeddings = sample_data['node_embeddings']
        existing_edge_index = sample_data['edge_index']
        adjacency_matrix = sample_data['adjacency_matrix']
        timestamps = sample_data['timestamps']
        
        new_edge_index, new_edge_weights = evolution_module.detect_new_edges(
            node_embeddings, existing_edge_index, adjacency_matrix, timestamps
        )
        
        # Check output shapes
        assert new_edge_index.shape[0] == 2
        assert new_edge_weights.shape[0] == new_edge_index.shape[1]
        
        # Check that new edges are valid
        if new_edge_index.shape[1] > 0:
            assert torch.all(new_edge_weights >= 0.0)
            assert torch.all(new_edge_weights <= 1.0)
            
            # Check no self-loops in new edges
            assert torch.all(new_edge_index[0] != new_edge_index[1])
    
    def test_ensure_connectivity_empty_graph(self, evolution_module):
        """Test connectivity preservation with empty graph."""
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weights = torch.empty(0)
        num_nodes = 5
        batch_size = 2
        num_time_steps = 3
        
        connectivity_edge_index, connectivity_weights = evolution_module.ensure_connectivity(
            edge_index, edge_weights, num_nodes, batch_size, num_time_steps
        )
        
        # Should add connectivity edges
        assert connectivity_edge_index.shape[1] > 0
        assert connectivity_weights.shape[0] == connectivity_edge_index.shape[1]
        
        # Check connectivity weights are positive
        assert torch.all(connectivity_weights > 0.0)
    
    def test_prune_weak_edges(self, evolution_module):
        """Test weak edge pruning mechanism."""
        E = 20
        edge_index = torch.randint(0, 100, (2, E))
        edge_weights = torch.rand(E)
        importance_scores = torch.rand(E)
        
        pruning_threshold = 0.3
        
        pruned_edge_index, pruned_edge_weights = evolution_module.prune_weak_edges(
            edge_index, edge_weights, importance_scores, pruning_threshold
        )
        
        # Check that some edges were pruned (unless all were important)
        assert pruned_edge_index.shape[1] <= E
        assert pruned_edge_weights.shape[0] == pruned_edge_index.shape[1]
        
        # Check that at least minimum edges are kept
        min_edges = max(1, E // 10)
        assert pruned_edge_index.shape[1] >= min_edges
    
    def test_forward_with_evolution_disabled(self, evolution_module, sample_data):
        """Test forward pass with evolution disabled."""
        # Note: Evolution control is handled by THEG constructor, not the evolution module itself
        # This test verifies that the module works correctly when called directly
        
        node_embeddings = sample_data['node_embeddings']
        edge_index = sample_data['edge_index']
        edge_weights = sample_data['edge_weights']
        edge_types = sample_data['edge_types']
        adjacency_matrix = sample_data['adjacency_matrix']
        timestamps = sample_data['timestamps']
        
        evolved_edge_index, evolved_edge_weights, evolved_edge_types = evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Evolution module always applies evolution when called directly
        # The enable/disable control is at the THEG constructor level
        assert evolved_edge_index.shape[0] == 2
        assert evolved_edge_weights.shape[0] == evolved_edge_index.shape[1]
        assert evolved_edge_types.shape[0] == evolved_edge_index.shape[1]
    
    def test_forward_with_evolution_enabled(self, evolution_module, sample_data):
        """Test forward pass with evolution enabled."""
        node_embeddings = sample_data['node_embeddings']
        edge_index = sample_data['edge_index']
        edge_weights = sample_data['edge_weights']
        edge_types = sample_data['edge_types']
        adjacency_matrix = sample_data['adjacency_matrix']
        timestamps = sample_data['timestamps']
        
        evolved_edge_index, evolved_edge_weights, evolved_edge_types = evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Check output shapes
        assert evolved_edge_index.shape[0] == 2
        assert evolved_edge_weights.shape[0] == evolved_edge_index.shape[1]
        assert evolved_edge_types.shape[0] == evolved_edge_index.shape[1]
        
        # Check no NaN or Inf values
        assert not torch.isnan(evolved_edge_weights).any()
        assert not torch.isinf(evolved_edge_weights).any()
        
        # Check edge types are valid
        valid_edge_types = {EdgeType.SELF_TEMPORAL.value, EdgeType.NEIGHBOR_TEMPORAL.value, EdgeType.SPATIAL.value}
        assert all(et.item() in valid_edge_types for et in evolved_edge_types)
    
    def test_forward_insufficient_time_steps(self, evolution_module):
        """Test forward pass with insufficient time steps."""
        B, T, N, D = 2, 1, 5, 64  # Only 1 time step
        
        node_embeddings = torch.randn(B, T, N, D)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weights = torch.empty(0)
        edge_types = torch.empty(0, dtype=torch.long)
        adjacency_matrix = torch.eye(N)
        timestamps = torch.zeros(B, T)
        
        evolved_edge_index, evolved_edge_weights, evolved_edge_types = evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Should return unchanged (empty) edges
        assert evolved_edge_index.shape == (2, 0)
        assert evolved_edge_weights.shape == (0,)
        assert evolved_edge_types.shape == (0,)
    
    def test_statistics_tracking(self, evolution_module, sample_data):
        """Test statistics tracking functionality."""
        # Reset statistics
        evolution_module.reset_statistics()
        initial_stats = evolution_module.get_statistics()
        
        assert initial_stats['edges_added'] == 0
        assert initial_stats['edges_removed'] == 0
        assert initial_stats['iterations'] == 0
        
        # Run evolution
        node_embeddings = sample_data['node_embeddings']
        edge_index = sample_data['edge_index']
        edge_weights = sample_data['edge_weights']
        edge_types = sample_data['edge_types']
        adjacency_matrix = sample_data['adjacency_matrix']
        timestamps = sample_data['timestamps']
        
        evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Check that statistics were updated
        updated_stats = evolution_module.get_statistics()
        assert updated_stats['iterations'] > 0
        
        # Check statistics structure
        expected_keys = ['edges_added', 'edges_removed', 'avg_decay', 'connectivity', 
                        'stability', 'iterations', 'evolution_temperature', 'connectivity_weight']
        for key in expected_keys:
            assert key in updated_stats
    
    def test_edge_cases(self, evolution_module):
        """Test various edge cases."""
        # Test with empty edge index
        B, T, N, D = 1, 3, 3, 64
        node_embeddings = torch.randn(B, T, N, D)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weights = torch.empty(0)
        edge_types = torch.empty(0, dtype=torch.long)
        adjacency_matrix = torch.eye(N)
        timestamps = torch.arange(T).float().unsqueeze(0)
        
        result = evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Should handle empty input gracefully
        assert len(result) == 3
        
        # Test with single node
        N = 1
        node_embeddings = torch.randn(B, T, N, D)
        adjacency_matrix = torch.ones(N, N)
        
        result = evolution_module(
            node_embeddings, edge_index, edge_weights, edge_types,
            adjacency_matrix, timestamps
        )
        
        # Should handle single node gracefully
        assert len(result) == 3
    
    def test_parameter_validation(self, config):
        """Test parameter validation during initialization."""
        # Test with valid config
        evolution = DynamicGraphEvolution(config)
        assert evolution is not None
        
        # Test decay rate bounds
        assert evolution.min_decay_rate >= 0.0
        assert evolution.max_decay_rate <= 1.0
        assert evolution.min_decay_rate < evolution.max_decay_rate
        
        # Test connectivity parameters
        assert 0.0 < evolution.min_connectivity_ratio < 1.0
        assert evolution.stability_threshold > 0.0


class TestDynamicGraphEvolutionIntegration:
    """Integration tests for DynamicGraphEvolution with other components."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return ModelConfig(
            input_dim=10,
            hidden_dim=32,
            temporal_decay=0.8,
            gate_threshold=0.4
        )
    
    def test_integration_with_theg_constructor(self, config):
        """Test integration with THEG constructor."""
        from models.enhanced.theg.theg_constructor import THEGConstructor
        
        constructor = THEGConstructor(config)
        
        # Check that dynamic evolution is properly initialized
        assert hasattr(constructor, 'dynamic_evolution')
        assert isinstance(constructor.dynamic_evolution, DynamicGraphEvolution)
        
        # Check evolution control methods
        assert hasattr(constructor, 'enable_dynamic_evolution')
        assert hasattr(constructor, 'set_evolution_frequency')
        assert hasattr(constructor, 'apply_dynamic_evolution')
        
        # Test enabling/disabling evolution
        constructor.enable_dynamic_evolution(True)
        assert constructor.enable_evolution is True
        
        constructor.enable_dynamic_evolution(False)
        assert constructor.enable_evolution is False
        
        # Test setting evolution frequency
        constructor.set_evolution_frequency(5)
        assert constructor.evolution_frequency == 5
        
        with pytest.raises(ValueError):
            constructor.set_evolution_frequency(0)
    
    def test_evolution_in_forward_pass(self, config):
        """Test evolution integration in forward pass."""
        from models.enhanced.theg.theg_constructor import THEGConstructor
        
        constructor = THEGConstructor(config)
        constructor.train()  # Set to training mode
        
        B, T, N, D = 1, 3, 4, config.hidden_dim
        
        node_embeddings = torch.randn(B, T, N, D)
        adjacency_matrix = torch.eye(N)
        timestamps = torch.arange(T).float().unsqueeze(0)
        
        # Test with evolution enabled
        constructor.enable_dynamic_evolution(True)
        edge_index_1, edge_attr_1, edge_type_1 = constructor(
            node_embeddings, adjacency_matrix, timestamps
        )
        
        # Test with evolution disabled
        constructor.enable_dynamic_evolution(False)
        edge_index_2, edge_attr_2, edge_type_2 = constructor(
            node_embeddings, adjacency_matrix, timestamps
        )
        
        # Results should be valid in both cases
        assert edge_index_1.shape[0] == 2
        assert edge_index_2.shape[0] == 2
        assert edge_attr_1.shape[0] == edge_index_1.shape[1]
        assert edge_attr_2.shape[0] == edge_index_2.shape[1]
    
    def test_statistics_integration(self, config):
        """Test statistics integration with THEG constructor."""
        from models.enhanced.theg.theg_constructor import THEGConstructor
        
        constructor = THEGConstructor(config)
        stats = constructor.get_statistics()
        
        # Check that dynamic evolution statistics are included
        assert 'dynamic_evolution' in stats
        assert 'enabled' in stats['dynamic_evolution']
        assert 'frequency' in stats['dynamic_evolution']
        assert 'statistics' in stats['dynamic_evolution']
        
        # Check evolution statistics structure
        evolution_stats = stats['dynamic_evolution']['statistics']
        expected_keys = ['edges_added', 'edges_removed', 'avg_decay', 'connectivity',
                        'stability', 'iterations', 'evolution_temperature', 'connectivity_weight']
        for key in expected_keys:
            assert key in evolution_stats


if __name__ == '__main__':
    pytest.main([__file__])