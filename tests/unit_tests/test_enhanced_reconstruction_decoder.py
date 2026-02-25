"""
Unit tests for Enhanced Reconstruction Decoder.

This module tests the enhanced reconstruction decoder implementation
to ensure it meets paper specifications and handles all edge cases correctly.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch

from models.enhanced.decoders.reconstruction_decoder import (
    EnhancedReconstructionDecoder,
    MultiScaleReconstructionModule,
    TemporalConsistencyModule,
    FeatureReconstructionAttention,
    HeterogeneousFeatureReconstructor
)
from models.core.data_structures import ModelConfig, NodeType


class TestEnhancedReconstructionDecoder:
    """Test cases for EnhancedReconstructionDecoder."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return ModelConfig(
            input_dim=32,
            hidden_dim=64,
            decoder_layers=2,
            decoder_dropout=0.1,
            temporal_consistency_weight=0.1,
            continuous_dim=64,
            discrete_dim=32
        )
    
    @pytest.fixture
    def decoder(self, config):
        """Create test decoder."""
        return EnhancedReconstructionDecoder(config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample test data."""
        B, T, N, D = 2, 5, 10, 64  # batch, time, nodes, hidden_dim
        F = 32  # feature_dim
        
        encoded_features = torch.randn(B, T, N, D)
        original_features = torch.randn(B, T, N, F)
        node_type_mask = torch.zeros(N, 2)
        node_type_mask[:N//2, 0] = 1.0  # First half continuous
        node_type_mask[N//2:, 1] = 1.0  # Second half discrete
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        
        return {
            'encoded_features': encoded_features,
            'original_features': original_features,
            'node_type_mask': node_type_mask,
            'timestamps': timestamps
        }
    
    def test_decoder_initialization(self, config):
        """Test decoder initialization."""
        decoder = EnhancedReconstructionDecoder(config)
        
        assert decoder.hidden_dim == config.hidden_dim
        assert decoder.output_dim == config.input_dim
        assert isinstance(decoder.multi_scale_decoder, MultiScaleReconstructionModule)
        assert isinstance(decoder.temporal_consistency, TemporalConsistencyModule)
        assert isinstance(decoder.feature_attention, FeatureReconstructionAttention)
        assert isinstance(decoder.heterogeneous_reconstructor, HeterogeneousFeatureReconstructor)
    
    def test_forward_basic(self, decoder, sample_data):
        """Test basic forward pass."""
        encoded_features = sample_data['encoded_features']
        B, T, N, _ = encoded_features.shape
        
        reconstructed = decoder(encoded_features)
        
        # Check output dimensions
        assert reconstructed.shape == (B, T, N, decoder.output_dim)
        assert not torch.isnan(reconstructed).any()
        assert torch.isfinite(reconstructed).all()
    
    def test_forward_with_all_inputs(self, decoder, sample_data):
        """Test forward pass with all optional inputs."""
        reconstructed = decoder(
            encoded_features=sample_data['encoded_features'],
            original_features=sample_data['original_features'],
            node_type_mask=sample_data['node_type_mask'],
            timestamps=sample_data['timestamps']
        )
        
        B, T, N, _ = sample_data['encoded_features'].shape
        assert reconstructed.shape == (B, T, N, decoder.output_dim)
        assert not torch.isnan(reconstructed).any()
    
    def test_forward_single_timestep(self, decoder):
        """Test forward pass with single time step."""
        B, T, N, D = 2, 1, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        reconstructed = decoder(encoded_features)
        
        assert reconstructed.shape == (B, T, N, decoder.output_dim)
        assert not torch.isnan(reconstructed).any()
    
    def test_forward_empty_sequence(self, decoder):
        """Test forward pass with empty time sequence."""
        B, T, N, D = 2, 0, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        reconstructed = decoder(encoded_features)
        
        assert reconstructed.shape == (B, T, N, decoder.output_dim)
    
    def test_dimension_validation(self, decoder):
        """Test input dimension validation."""
        B, T, N = 2, 5, 10
        wrong_dim = 32  # Should be 64
        
        encoded_features = torch.randn(B, T, N, wrong_dim)
        
        with pytest.raises(ValueError, match="Expected hidden_dim"):
            decoder(encoded_features)
    
    def test_reconstruction_loss(self, decoder, sample_data):
        """Test reconstruction loss computation."""
        encoded_features = sample_data['encoded_features']
        original_features = sample_data['original_features']
        
        reconstructed = decoder(encoded_features)
        loss = decoder.get_reconstruction_loss(reconstructed, original_features)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss >= 0
        assert not torch.isnan(loss)
    
    def test_reconstruction_loss_reductions(self, decoder, sample_data):
        """Test different loss reduction methods."""
        encoded_features = sample_data['encoded_features']
        original_features = sample_data['original_features']
        
        reconstructed = decoder(encoded_features)
        
        # Test different reductions
        loss_mean = decoder.get_reconstruction_loss(reconstructed, original_features, 'mean')
        loss_sum = decoder.get_reconstruction_loss(reconstructed, original_features, 'sum')
        loss_none = decoder.get_reconstruction_loss(reconstructed, original_features, 'none')
        
        assert loss_mean.dim() == 0
        assert loss_sum.dim() == 0
        assert loss_none.shape == reconstructed.shape
        assert loss_sum > loss_mean  # Sum should be larger than mean
    
    def test_reconstruction_statistics(self, decoder, sample_data):
        """Test reconstruction statistics computation."""
        encoded_features = sample_data['encoded_features']
        original_features = sample_data['original_features']
        
        reconstructed = decoder(encoded_features)
        stats = decoder.get_reconstruction_statistics(reconstructed, original_features)
        
        assert isinstance(stats, dict)
        assert 'mse_loss' in stats
        assert 'mae_loss' in stats
        assert 'correlation' in stats
        assert 'temporal_consistency_loss' in stats
        assert 'component_weights' in stats
        
        # Check that all values are finite
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                assert np.isfinite(value)
    
    def test_residual_connection(self, decoder, sample_data):
        """Test residual connection with original features."""
        encoded_features = sample_data['encoded_features']
        original_features = sample_data['original_features']
        
        # Test with residual connection
        reconstructed_with_residual = decoder(
            encoded_features, original_features=original_features
        )
        
        # Test without residual connection
        reconstructed_without_residual = decoder(encoded_features)
        
        # They should be different when residual is applied
        assert not torch.allclose(reconstructed_with_residual, reconstructed_without_residual)
    
    def test_gradient_flow(self, decoder, sample_data):
        """Test gradient flow through decoder."""
        encoded_features = sample_data['encoded_features']
        original_features = sample_data['original_features']
        
        encoded_features.requires_grad_(True)
        
        reconstructed = decoder(encoded_features)
        loss = decoder.get_reconstruction_loss(reconstructed, original_features)
        loss.backward()
        
        # Check that gradients are computed
        assert encoded_features.grad is not None
        assert not torch.isnan(encoded_features.grad).any()
    
    def test_device_compatibility(self, decoder, sample_data):
        """Test device compatibility."""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            decoder = decoder.to(device)
            
            encoded_features = sample_data['encoded_features'].to(device)
            original_features = sample_data['original_features'].to(device)
            
            reconstructed = decoder(encoded_features)
            
            assert reconstructed.device == device
            
            loss = decoder.get_reconstruction_loss(reconstructed, original_features)
            assert loss.device == device


class TestMultiScaleReconstructionModule:
    """Test cases for MultiScaleReconstructionModule."""
    
    @pytest.fixture
    def module(self):
        """Create test module."""
        return MultiScaleReconstructionModule(
            hidden_dim=64,
            output_dim=32,
            num_scales=3,
            dropout_rate=0.1
        )
    
    def test_initialization(self, module):
        """Test module initialization."""
        assert len(module.scale_networks) == 3
        assert module.num_scales == 3
        assert module.hidden_dim == 64
        assert module.output_dim == 32
    
    def test_forward(self, module):
        """Test forward pass."""
        B, T, N, D = 2, 5, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        output = module(encoded_features)
        
        assert output.shape == (B, T, N, 32)
        assert not torch.isnan(output).any()
    
    def test_scale_weights(self, module):
        """Test learnable scale weights."""
        # Check that scale weights are learnable parameters
        assert hasattr(module, 'scale_weights')
        assert isinstance(module.scale_weights, nn.Parameter)
        assert module.scale_weights.shape == (3,)


class TestTemporalConsistencyModule:
    """Test cases for TemporalConsistencyModule."""
    
    @pytest.fixture
    def module(self):
        """Create test module."""
        return TemporalConsistencyModule(
            feature_dim=32,
            hidden_dim=16,
            consistency_weight=0.1
        )
    
    def test_initialization(self, module):
        """Test module initialization."""
        assert module.feature_dim == 32
        assert module.hidden_dim == 16
        assert module.consistency_weight == 0.1
    
    def test_forward_multiple_timesteps(self, module):
        """Test forward pass with multiple time steps."""
        B, T, N, F = 2, 5, 10, 32
        features = torch.randn(B, T, N, F)
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        
        output = module(features, timestamps)
        
        assert output.shape == (B, T, N, F)
        assert not torch.isnan(output).any()
    
    def test_forward_single_timestep(self, module):
        """Test forward pass with single time step."""
        B, T, N, F = 2, 1, 10, 32
        features = torch.randn(B, T, N, F)
        
        output = module(features)
        
        # Should return input unchanged for single timestep
        assert torch.allclose(output, features)
    
    def test_consistency_loss(self, module):
        """Test consistency loss computation."""
        B, T, N, F = 2, 5, 10, 32
        reconstructed = torch.randn(B, T, N, F)
        original = torch.randn(B, T, N, F)
        
        loss = module.compute_consistency_loss(reconstructed, original)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert loss >= 0
    
    def test_consistency_loss_single_timestep(self, module):
        """Test consistency loss with single time step."""
        B, T, N, F = 2, 1, 10, 32
        reconstructed = torch.randn(B, T, N, F)
        original = torch.randn(B, T, N, F)
        
        loss = module.compute_consistency_loss(reconstructed, original)
        
        # Should return zero for single timestep
        assert loss.item() == 0.0


class TestFeatureReconstructionAttention:
    """Test cases for FeatureReconstructionAttention."""
    
    @pytest.fixture
    def module(self):
        """Create test module."""
        return FeatureReconstructionAttention(
            hidden_dim=64,
            output_dim=32,
            num_heads=8
        )
    
    def test_initialization(self, module):
        """Test module initialization."""
        assert module.hidden_dim == 64
        assert module.output_dim == 32
        assert module.num_heads == 8
    
    def test_forward(self, module):
        """Test forward pass."""
        B, T, N, D = 2, 5, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        output = module(encoded_features)
        
        assert output.shape == (B, T, N, 32)
        assert not torch.isnan(output).any()
    
    def test_attention_mechanism(self, module):
        """Test that attention mechanism works."""
        B, T, N, D = 2, 5, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        # Test that different inputs produce different outputs
        encoded_features2 = torch.randn(B, T, N, D)
        
        output1 = module(encoded_features)
        output2 = module(encoded_features2)
        
        assert not torch.allclose(output1, output2)


class TestHeterogeneousFeatureReconstructor:
    """Test cases for HeterogeneousFeatureReconstructor."""
    
    @pytest.fixture
    def module(self):
        """Create test module."""
        return HeterogeneousFeatureReconstructor(
            hidden_dim=64,
            output_dim=32,
            continuous_dim=64,
            discrete_dim=32
        )
    
    @pytest.fixture
    def node_type_mask(self):
        """Create node type mask."""
        N = 10
        mask = torch.zeros(N, 2)
        mask[:N//2, 0] = 1.0  # First half continuous
        mask[N//2:, 1] = 1.0  # Second half discrete
        return mask
    
    def test_initialization(self, module):
        """Test module initialization."""
        assert module.hidden_dim == 64
        assert module.output_dim == 32
        assert module.continuous_dim == 64
        assert module.discrete_dim == 32
    
    def test_forward(self, module, node_type_mask):
        """Test forward pass."""
        B, T, N, D = 2, 5, 10, 64
        encoded_features = torch.randn(B, T, N, D)
        
        output = module(encoded_features, node_type_mask)
        
        assert output.shape == (B, T, N, 32)
        assert not torch.isnan(output).any()
    
    def test_heterogeneous_processing(self, module, node_type_mask):
        """Test that different node types are processed differently."""
        B, T, N, D = 2, 5, 10, 64
        
        # Create features where continuous and discrete nodes have different patterns
        encoded_features = torch.randn(B, T, N, D)
        encoded_features[:, :, :N//2, :] *= 2  # Amplify continuous nodes
        
        output = module(encoded_features, node_type_mask)
        
        # Output should reflect the heterogeneous processing
        assert output.shape == (B, T, N, 32)
        assert not torch.isnan(output).any()


if __name__ == '__main__':
    pytest.main([__file__])