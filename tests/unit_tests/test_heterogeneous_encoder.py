"""
Unit tests for the heterogeneous node encoder implementation.

These tests verify the correct behavior of the true heterogeneous node encoding
system with specific examples and edge cases.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

from models.core.data_structures import ModelConfig, NodeTypeRegistry, NodeType
from models.encoders.heterogeneous_node_encoder import HeterogeneousNodeEncoder, NodeTypeAwareEmbedding
from models.encoders.node_type_aware_encoder import NodeTypeAwareEncoder


class TestNodeTypeAwareEmbedding:
    """Test the NodeTypeAwareEmbedding component."""
    
    def test_initialization(self):
        """Test proper initialization of NodeTypeAwareEmbedding."""
        embedding = NodeTypeAwareEmbedding(
            input_dim=10,
            hidden_dim=64,
            node_type_embedding_dim=32
        )
        
        assert embedding.input_dim == 10
        assert embedding.hidden_dim == 64
        assert embedding.node_type_embedding_dim == 32
        
        # Check that pathways are properly initialized
        assert isinstance(embedding.continuous_pathway, nn.Sequential)
        assert isinstance(embedding.discrete_pathway, nn.Sequential)
        
    def test_forward_pass_dimensions(self):
        """Test that forward pass produces correct output dimensions."""
        B, T, N, F = 2, 5, 10, 8
        D = 64
        
        embedding = NodeTypeAwareEmbedding(
            input_dim=F,
            hidden_dim=D,
            node_type_embedding_dim=32
        )
        
        # Create test inputs
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:5, 0] = 1.0  # First 5 nodes are continuous
        node_type_mask[5:, 1] = 1.0  # Last 5 nodes are discrete
        
        type_embeddings = torch.randn(2, 32)
        
        # Forward pass
        output = embedding(x, node_type_mask, type_embeddings)
        
        # Check output dimensions
        assert output.shape == (B, T, N, D)
        
    def test_mixed_node_types(self):
        """Test processing with mixed continuous and discrete nodes."""
        B, T, N, F = 1, 3, 6, 4
        D = 32
        
        embedding = NodeTypeAwareEmbedding(
            input_dim=F,
            hidden_dim=D,
            node_type_embedding_dim=16
        )
        
        # Create mixed node types
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:3, 0] = 1.0  # Continuous nodes
        node_type_mask[3:, 1] = 1.0  # Discrete nodes
        
        type_embeddings = torch.randn(2, 16)
        
        output = embedding(x, node_type_mask, type_embeddings)
        
        # Output should be different for continuous vs discrete nodes
        continuous_output = output[:, :, :3, :]
        discrete_output = output[:, :, 3:, :]
        
        # They should not be identical (with high probability)
        assert not torch.allclose(continuous_output.mean(), discrete_output.mean(), atol=1e-3)


class TestHeterogeneousNodeEncoder:
    """Test the main HeterogeneousNodeEncoder class."""
    
    def setup_method(self):
        """Set up test configuration."""
        self.config = ModelConfig(
            input_dim=20,
            hidden_dim=64,
            num_heads=8,
            node_type_embedding_dim=32
        )
        
    def test_initialization(self):
        """Test proper initialization of HeterogeneousNodeEncoder."""
        encoder = HeterogeneousNodeEncoder(self.config)
        
        assert encoder.input_dim == 20
        assert encoder.hidden_dim == 64
        assert encoder.node_type_embedding_dim == 32
        
        # Check components are initialized
        assert hasattr(encoder, 'node_type_embedding')
        assert hasattr(encoder, 'type_embeddings')
        assert hasattr(encoder, 'pos_encoding')
        assert hasattr(encoder, 'output_projection')
        
    def test_forward_pass_basic(self):
        """Test basic forward pass functionality."""
        encoder = HeterogeneousNodeEncoder(self.config)
        
        B, T, N, F = 2, 4, 8, 20
        
        # Create test data
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:4, 0] = 1.0  # First half continuous
        node_type_mask[4:, 1] = 1.0  # Second half discrete
        
        # Forward pass
        output = encoder(x, node_type_mask)
        
        # Check output shape
        assert output.shape == (B, T, N, 64)
        
        # Check output is not all zeros
        assert not torch.allclose(output, torch.zeros_like(output))
        
    def test_node_type_preservation(self):
        """Test that node type information is preserved throughout processing."""
        encoder = HeterogeneousNodeEncoder(self.config)
        
        B, T, N, F = 1, 2, 4, 20
        
        # Create identical inputs for different node types
        x = torch.ones(B, T, N, F)  # Identical features
        
        # Different node type masks
        mask1 = torch.zeros(N, 2)
        mask1[:, 0] = 1.0  # All continuous
        
        mask2 = torch.zeros(N, 2)
        mask2[:, 1] = 1.0  # All discrete
        
        # Forward passes
        output1 = encoder(x, mask1)
        output2 = encoder(x, mask2)
        
        # Outputs should be different due to different processing pathways
        assert not torch.allclose(output1, output2, atol=1e-3)
        
    def test_input_validation(self):
        """Test input validation functionality."""
        encoder = HeterogeneousNodeEncoder(self.config)
        
        # Test wrong input dimensions
        with pytest.raises(ValueError, match="Expected 4D input tensor"):
            encoder(torch.randn(2, 4, 8), torch.zeros(8, 2))
            
        # Test wrong feature dimension
        with pytest.raises(ValueError, match="Input feature dim"):
            encoder(torch.randn(2, 4, 8, 15), torch.zeros(8, 2))  # Wrong F
            
        # Test wrong node type mask shape
        with pytest.raises(ValueError, match="Expected node_type_mask shape"):
            encoder(torch.randn(2, 4, 8, 20), torch.zeros(8, 3))  # Wrong mask shape
            
        # Test invalid node type mask (sum != 1)
        invalid_mask = torch.zeros(8, 2)
        invalid_mask[0, :] = 0.5  # Sum = 1.0, but not exactly 1 for others
        with pytest.raises(ValueError, match="exactly one type"):
            encoder(torch.randn(2, 4, 8, 20), invalid_mask)
            
    def test_with_node_type_registry(self):
        """Test integration with NodeTypeRegistry."""
        encoder = HeterogeneousNodeEncoder(self.config)
        
        # Create registry
        registry = NodeTypeRegistry(num_nodes=6, embedding_dim=32)
        registry.register_node(0, NodeType.CONTINUOUS)
        registry.register_node(1, NodeType.CONTINUOUS)
        registry.register_node(2, NodeType.DISCRETE)
        registry.register_node(3, NodeType.DISCRETE)
        registry.register_node(4, NodeType.CONTINUOUS)
        registry.register_node(5, NodeType.DISCRETE)
        
        # Test data
        x = torch.randn(1, 3, 6, 20)
        
        # Encode using registry
        output = encoder.encode_with_registry(x, registry)
        
        assert output.shape == (1, 3, 6, 64)
        
    def test_get_output_dim(self):
        """Test get_output_dim method."""
        encoder = HeterogeneousNodeEncoder(self.config)
        assert encoder.get_output_dim() == 64
        
    def test_get_node_type_embeddings(self):
        """Test retrieval of learned type embeddings."""
        encoder = HeterogeneousNodeEncoder(self.config)
        embeddings = encoder.get_node_type_embeddings()
        
        assert embeddings.shape == (2, 32)
        assert not torch.allclose(embeddings, torch.zeros_like(embeddings))


class TestNodeTypeAwareEncoder:
    """Test the advanced NodeTypeAwareEncoder class."""
    
    def setup_method(self):
        """Set up test configuration."""
        self.config = ModelConfig(
            input_dim=16,
            hidden_dim=64,
            num_heads=8,
            attention_dropout=0.1,
            node_type_embedding_dim=32
        )
        
    def test_initialization(self):
        """Test proper initialization."""
        encoder = NodeTypeAwareEncoder(self.config)
        
        assert encoder.input_dim == 16
        assert encoder.hidden_dim == 64
        
        # Check components
        assert hasattr(encoder, 'type_inference')
        assert hasattr(encoder, 'continuous_encoder')
        assert hasattr(encoder, 'discrete_encoder')
        assert hasattr(encoder, 'continuous_attention')
        assert hasattr(encoder, 'discrete_attention')
        
    def test_forward_with_explicit_mask(self):
        """Test forward pass with explicit node type mask."""
        encoder = NodeTypeAwareEncoder(self.config)
        
        B, T, N, F = 2, 3, 6, 16
        
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:3, 0] = 1.0  # Continuous
        node_type_mask[3:, 1] = 1.0  # Discrete
        
        output = encoder(x, node_type_mask)
        
        assert output.shape == (B, T, N, 64)
        
    def test_forward_with_type_inference(self):
        """Test forward pass with automatic type inference."""
        encoder = NodeTypeAwareEncoder(self.config)
        
        B, T, N, F = 1, 2, 4, 16
        
        x = torch.randn(B, T, N, F)
        
        # Forward pass without explicit mask
        output = encoder(x, node_type_mask=None)
        
        assert output.shape == (B, T, N, 64)
        
    def test_type_inference(self):
        """Test standalone type inference functionality."""
        encoder = NodeTypeAwareEncoder(self.config)
        
        B, T, N, F = 1, 5, 8, 16
        
        # Create data with different characteristics
        x = torch.randn(B, T, N, F)
        
        # Infer types
        type_probs = encoder.infer_node_types(x)
        
        assert type_probs.shape == (N, 2)
        assert torch.allclose(type_probs.sum(dim=1), torch.ones(N), atol=1e-5)
        
    def test_cross_type_interaction(self):
        """Test that cross-type interaction produces different results."""
        encoder = NodeTypeAwareEncoder(self.config)
        
        B, T, N, F = 1, 2, 4, 16
        
        # Create data where all nodes have same features but different types
        x = torch.ones(B, T, N, F)
        
        mask1 = torch.zeros(N, 2)
        mask1[:, 0] = 1.0  # All continuous
        
        mask2 = torch.zeros(N, 2)
        mask2[:2, 0] = 1.0  # Mixed types
        mask2[2:, 1] = 1.0
        
        output1 = encoder(x, mask1)
        output2 = encoder(x, mask2)
        
        # Should produce different outputs due to cross-type interaction
        assert not torch.allclose(output1, output2, atol=1e-3)


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_single_node_type(self):
        """Test with only one type of nodes."""
        config = ModelConfig(input_dim=10, hidden_dim=32)
        encoder = HeterogeneousNodeEncoder(config)
        
        B, T, N, F = 1, 2, 5, 10
        
        x = torch.randn(B, T, N, F)
        
        # All continuous nodes
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:, 0] = 1.0
        
        output = encoder(x, node_type_mask)
        assert output.shape == (B, T, N, 32)
        
        # All discrete nodes
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:, 1] = 1.0
        
        output = encoder(x, node_type_mask)
        assert output.shape == (B, T, N, 32)
        
    def test_single_node(self):
        """Test with single node."""
        config = ModelConfig(input_dim=8, hidden_dim=16)
        encoder = HeterogeneousNodeEncoder(config)
        
        B, T, N, F = 1, 1, 1, 8
        
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.tensor([[1.0, 0.0]])  # Single continuous node
        
        output = encoder(x, node_type_mask)
        assert output.shape == (B, T, N, 16)
        
    def test_large_batch_size(self):
        """Test with large batch size."""
        config = ModelConfig(input_dim=12, hidden_dim=48)
        encoder = HeterogeneousNodeEncoder(config)
        
        B, T, N, F = 100, 10, 20, 12
        
        x = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:10, 0] = 1.0  # Half continuous
        node_type_mask[10:, 1] = 1.0  # Half discrete
        
        output = encoder(x, node_type_mask)
        assert output.shape == (B, T, N, 48)
        
    def test_zero_features(self):
        """Test behavior with zero input features."""
        config = ModelConfig(input_dim=5, hidden_dim=24, num_heads=4)  # Make divisible
        encoder = HeterogeneousNodeEncoder(config)
        
        B, T, N, F = 2, 3, 4, 5
        
        x = torch.zeros(B, T, N, F)  # All zero features
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:2, 0] = 1.0
        node_type_mask[2:, 1] = 1.0
        
        output = encoder(x, node_type_mask)
        
        # Should still produce valid output (not all zeros due to embeddings)
        assert output.shape == (B, T, N, 24)
        assert not torch.allclose(output, torch.zeros_like(output))


if __name__ == "__main__":
    pytest.main([__file__])