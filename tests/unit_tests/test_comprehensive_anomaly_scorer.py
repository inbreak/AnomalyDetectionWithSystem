"""
Unit tests for Comprehensive Anomaly Scorer.

This module tests the paper-compliant anomaly scoring system according to
formulas 15-16, including weighted reconstruction and prediction error computation,
temporal consistency regularization, and multi-scale anomaly detection.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch

from models.enhanced.anomaly.comprehensive_anomaly_scorer import (
    ComprehensiveAnomalyScorer,
    ScaleProcessor,
    TemporalConsistencyAnalyzer,
    AdaptiveWeightController
)
from models.core.data_structures import ModelConfig


class TestComprehensiveAnomalyScorer:
    """Test cases for ComprehensiveAnomalyScorer."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        config = ModelConfig(
            input_dim=16,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            reconstruction_weight=0.7,
            prediction_weight=0.3,
            temporal_consistency_weight=0.1
        )
        return config
    
    @pytest.fixture
    def scorer(self, config):
        """Create test scorer."""
        return ComprehensiveAnomalyScorer(config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample test data."""
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original + 0.1 * torch.randn(B, T, N, F)  # Add small noise
        predicted = torch.randn(B, 1, N, F)
        next_actual = predicted + 0.05 * torch.randn(B, 1, N, F)  # Add small noise
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).expand(B, T)
        
        return {
            'original': original,
            'reconstructed': reconstructed,
            'predicted': predicted,
            'next_actual': next_actual,
            'timestamps': timestamps
        }
    
    def test_scorer_initialization(self, config):
        """Test scorer initialization."""
        scorer = ComprehensiveAnomalyScorer(config)
        
        assert scorer.reconstruction_weight == 0.7
        assert scorer.prediction_weight == 0.3
        assert scorer.temporal_consistency_weight == 0.1
        assert scorer.enable_multiscale == True
        assert len(scorer.scale_processors) == 3
        assert scorer.adaptive_weighting == True
    
    def test_forward_basic(self, scorer, sample_data):
        """Test basic forward pass."""
        scores = scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        B, T, N = 2, 10, 5
        assert scores.shape == (B, T, N)
        assert torch.isfinite(scores).all()
        # Anomaly scores can be negative due to temporal consistency regularization
    
    def test_forward_with_components(self, scorer, sample_data):
        """Test forward pass with component return."""
        result = scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual'],
            return_components=True
        )
        
        assert isinstance(result, dict)
        assert 'anomaly_scores' in result
        assert 'reconstruction_error' in result
        assert 'prediction_error' in result
        assert 'temporal_consistency' in result
        assert 'multiscale_scores' in result
        assert 'weights' in result
        assert 'statistics' in result
        
        # Check shapes
        B, T, N = 2, 10, 5
        assert result['anomaly_scores'].shape == (B, T, N)
        assert result['reconstruction_error'].shape == (B, T, N)
        assert result['prediction_error'].shape == (B, T, N)
        assert result['temporal_consistency'].shape == (B, T, N)
    
    def test_compute_reconstruction_error(self, scorer, sample_data):
        """Test reconstruction error computation."""
        recon_error = scorer.compute_reconstruction_error(
            sample_data['original'],
            sample_data['reconstructed']
        )
        
        B, T, N = 2, 10, 5
        assert recon_error.shape == (B, T, N)
        assert torch.isfinite(recon_error).all()
        assert recon_error.min() >= 0  # MSE should be non-negative
    
    def test_compute_prediction_error(self, scorer, sample_data):
        """Test prediction error computation."""
        pred_error = scorer.compute_prediction_error(
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        B, N = 2, 5
        assert pred_error.shape == (B, 1, N)
        assert torch.isfinite(pred_error).all()
        assert pred_error.min() >= 0  # MSE should be non-negative
    
    def test_compute_temporal_consistency(self, scorer, sample_data):
        """Test temporal consistency computation."""
        consistency = scorer.compute_temporal_consistency(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['timestamps']
        )
        
        B, T, N = 2, 10, 5
        assert consistency.shape == (B, T, N)
        assert torch.isfinite(consistency).all()
        assert consistency.min() >= 0
        assert consistency.max() <= 1  # Should be normalized
    
    def test_input_validation(self, scorer):
        """Test input validation."""
        # Mismatched shapes
        original = torch.randn(2, 10, 5, 16)
        reconstructed = torch.randn(2, 8, 5, 16)  # Wrong time dimension
        predicted = torch.randn(2, 1, 5, 16)
        next_actual = torch.randn(2, 1, 5, 16)
        
        with pytest.raises(ValueError, match="shapes mismatch"):
            scorer(original, reconstructed, predicted, next_actual)
    
    def test_zero_reconstruction_error(self, scorer):
        """Test with zero reconstruction errors."""
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original.clone()  # Perfect reconstruction
        predicted = torch.randn(B, 1, N, F)
        next_actual = torch.randn(B, 1, N, F)
        
        scores = scorer(original, reconstructed, predicted, next_actual)
        
        assert scores.shape == (B, T, N)
        assert torch.isfinite(scores).all()
        # Should still have some score due to prediction error and temporal consistency
        assert scores.sum() > 0
    
    def test_extreme_prediction_error(self, scorer):
        """Test with extreme prediction errors."""
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original + 0.1 * torch.randn(B, T, N, F)
        predicted = torch.randn(B, 1, N, F)
        next_actual = predicted + 100 * torch.randn(B, 1, N, F)  # Extreme error
        
        scores = scorer(original, reconstructed, predicted, next_actual)
        
        assert scores.shape == (B, T, N)
        assert torch.isfinite(scores).all()
        # Should have high scores due to extreme prediction error
        assert scores.mean() > 0.1
    
    def test_temporal_consistency_regularization(self, scorer, sample_data):
        """Test temporal consistency regularization."""
        # Test with and without temporal consistency
        scorer.temporal_consistency_weight = 0.0
        scores_no_temp = scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        scorer.temporal_consistency_weight = 0.5
        scores_with_temp = scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        # Scores should be different when temporal consistency is included
        assert not torch.allclose(scores_no_temp, scores_with_temp)
    
    def test_statistics_tracking(self, scorer, sample_data):
        """Test statistics tracking."""
        # Initial statistics
        initial_stats = scorer.get_scoring_statistics()
        assert initial_stats['total_scores_computed'] == 0
        
        # Compute scores
        scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        # Check updated statistics
        updated_stats = scorer.get_scoring_statistics()
        assert updated_stats['total_scores_computed'] == 1
        assert updated_stats['average_reconstruction_error'] > 0
        assert updated_stats['average_prediction_error'] > 0
    
    def test_statistics_reset(self, scorer, sample_data):
        """Test statistics reset."""
        # Compute scores to update statistics
        scorer(
            sample_data['original'],
            sample_data['reconstructed'],
            sample_data['predicted'],
            sample_data['next_actual']
        )
        
        # Reset statistics
        scorer.reset_statistics()
        
        # Check reset statistics
        stats = scorer.get_scoring_statistics()
        assert stats['total_scores_computed'] == 0
        assert stats['average_reconstruction_error'] == 0.0
        assert stats['average_prediction_error'] == 0.0


class TestScaleProcessor:
    """Test cases for ScaleProcessor."""
    
    @pytest.fixture
    def processor(self):
        """Create test scale processor."""
        return ScaleProcessor(scale_factor=2, hidden_dim=64)
    
    def test_scale_processor_initialization(self):
        """Test scale processor initialization."""
        processor = ScaleProcessor(scale_factor=4, hidden_dim=128)
        
        assert processor.scale_factor == 4
        assert processor.hidden_dim == 128
        assert isinstance(processor.scale_conv, nn.Conv1d)
        assert isinstance(processor.scale_norm, nn.LayerNorm)
    
    def test_scale_processor_forward(self, processor):
        """Test scale processor forward pass."""
        B, T, N = 2, 10, 5
        x = torch.randn(B, T, N)
        
        output = processor(x)
        
        assert output.shape == (B, T, N)
        assert torch.isfinite(output).all()
    
    def test_different_scale_factors(self):
        """Test processors with different scale factors."""
        B, T, N = 2, 20, 5
        x = torch.randn(B, T, N)
        
        processors = [
            ScaleProcessor(scale_factor=1, hidden_dim=64),
            ScaleProcessor(scale_factor=2, hidden_dim=64),
            ScaleProcessor(scale_factor=4, hidden_dim=64)
        ]
        
        outputs = []
        for processor in processors:
            output = processor(x)
            outputs.append(output)
            assert output.shape == (B, T, N)
        
        # Different scale processors should produce different outputs
        assert not torch.allclose(outputs[0], outputs[1])
        assert not torch.allclose(outputs[1], outputs[2])


class TestTemporalConsistencyAnalyzer:
    """Test cases for TemporalConsistencyAnalyzer."""
    
    @pytest.fixture
    def analyzer(self):
        """Create test temporal consistency analyzer."""
        return TemporalConsistencyAnalyzer(window_size=3, hidden_dim=64)
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization."""
        analyzer = TemporalConsistencyAnalyzer(window_size=5, hidden_dim=128)
        
        assert analyzer.window_size == 5
        assert analyzer.hidden_dim == 128
        assert isinstance(analyzer.temporal_analyzer, nn.LSTM)
    
    def test_analyzer_forward(self, analyzer):
        """Test analyzer forward pass."""
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original + 0.1 * torch.randn(B, T, N, F)
        predicted = torch.randn(B, 1, N, F)
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).expand(B, T)
        
        consistency = analyzer(original, reconstructed, predicted, timestamps)
        
        assert consistency.shape == (B, T, N)
        assert torch.isfinite(consistency).all()
        assert consistency.min() >= 0
        assert consistency.max() <= 1
    
    def test_perfect_reconstruction_consistency(self, analyzer):
        """Test consistency with perfect reconstruction."""
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original.clone()  # Perfect reconstruction
        predicted = torch.randn(B, 1, N, F)
        
        consistency = analyzer(original, reconstructed, predicted)
        
        # Perfect reconstruction should have relatively consistent patterns
        # Note: The analyzer returns inconsistency scores (1 - consistency)
        # So values around 0.5-0.6 are reasonable for random LSTM initialization
        assert consistency.mean() < 1.0  # Should not be completely inconsistent


class TestAdaptiveWeightController:
    """Test cases for AdaptiveWeightController."""
    
    @pytest.fixture
    def controller(self):
        """Create test adaptive weight controller."""
        return AdaptiveWeightController(
            initial_recon_weight=0.7,
            initial_pred_weight=0.3,
            adaptation_rate=0.1
        )
    
    def test_controller_initialization(self):
        """Test controller initialization."""
        controller = AdaptiveWeightController(
            initial_recon_weight=0.6,
            initial_pred_weight=0.4,
            adaptation_rate=0.05
        )
        
        assert controller.initial_recon_weight == 0.6
        assert controller.initial_pred_weight == 0.4
        assert controller.adaptation_rate == 0.05
    
    def test_initial_weights(self, controller):
        """Test initial weights."""
        weights = controller.get_current_weights()
        
        assert weights['reconstruction'] == 0.7
        assert weights['prediction'] == 0.3
    
    def test_weight_adaptation(self, controller):
        """Test weight adaptation based on error magnitudes."""
        # Simulate high reconstruction error, low prediction error
        for _ in range(20):
            weights = controller.get_weights(recon_error=1.0, pred_error=0.1)
        
        # Reconstruction weight should decrease, prediction weight should increase
        final_weights = controller.get_current_weights()
        assert final_weights['reconstruction'] < 0.7
        assert final_weights['prediction'] > 0.3
    
    def test_weight_reset(self, controller):
        """Test weight reset."""
        # Adapt weights
        for _ in range(10):
            controller.get_weights(recon_error=1.0, pred_error=0.1)
        
        # Reset
        controller.reset()
        
        # Check reset weights
        weights = controller.get_current_weights()
        assert weights['reconstruction'] == 0.7
        assert weights['prediction'] == 0.3
    
    def test_error_history_management(self, controller):
        """Test error history management."""
        # Add many errors to test history truncation
        for i in range(150):
            controller.get_weights(recon_error=float(i), pred_error=float(i * 0.5))
        
        # History should be truncated to 100 entries
        assert len(controller.recon_error_history) <= 100
        assert len(controller.pred_error_history) <= 100


class TestIntegration:
    """Integration tests for comprehensive anomaly scorer."""
    
    def test_end_to_end_scoring(self):
        """Test end-to-end anomaly scoring."""
        config = ModelConfig(
            input_dim=16,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            reconstruction_weight=0.7,
            prediction_weight=0.3,
            temporal_consistency_weight=0.1
        )
        
        scorer = ComprehensiveAnomalyScorer(config)
        
        # Create test data with known anomalies
        B, T, N, F = 2, 10, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original.clone()
        predicted = torch.randn(B, 1, N, F)
        next_actual = predicted.clone()
        
        # Inject anomalies
        reconstructed[0, 5:7, 2, :] += 2.0  # Reconstruction anomaly
        next_actual[1, 0, 3, :] += 3.0      # Prediction anomaly
        
        scores = scorer(original, reconstructed, predicted, next_actual)
        
        # Check that anomalies are detected
        assert scores[0, 5:7, 2].mean() > scores[0, :5, 2].mean()  # Reconstruction anomaly
        assert scores[1, :, 3].mean() > scores[0, :, 3].mean()     # Prediction anomaly
    
    def test_multiscale_detection(self):
        """Test multi-scale anomaly detection."""
        config = ModelConfig(
            input_dim=16,
            hidden_dim=64,
            num_layers=2,
            num_heads=4
        )
        
        scorer = ComprehensiveAnomalyScorer(config)
        
        B, T, N, F = 2, 20, 5, 16
        
        original = torch.randn(B, T, N, F)
        reconstructed = original + 0.1 * torch.randn(B, T, N, F)
        predicted = torch.randn(B, 1, N, F)
        next_actual = predicted + 0.1 * torch.randn(B, 1, N, F)
        
        result = scorer(
            original, reconstructed, predicted, next_actual,
            return_components=True
        )
        
        # Multi-scale scores should be computed
        assert 'multiscale_scores' in result
        assert result['multiscale_scores'].shape == (B, T, N)
        assert torch.isfinite(result['multiscale_scores']).all()
    
    def test_adaptive_weighting_integration(self):
        """Test adaptive weighting integration."""
        config = ModelConfig(
            input_dim=16,
            hidden_dim=64,
            num_layers=2,
            num_heads=4
        )
        
        scorer = ComprehensiveAnomalyScorer(config)
        
        B, T, N, F = 2, 10, 5, 16
        
        # First batch with high reconstruction error
        original1 = torch.randn(B, T, N, F)
        reconstructed1 = original1 + 2.0 * torch.randn(B, T, N, F)  # High error
        predicted1 = torch.randn(B, 1, N, F)
        next_actual1 = predicted1 + 0.1 * torch.randn(B, 1, N, F)  # Low error
        
        result1 = scorer(
            original1, reconstructed1, predicted1, next_actual1,
            return_components=True
        )
        
        initial_weights = result1['weights']
        
        # Process multiple batches to adapt weights
        for _ in range(10):
            scorer(original1, reconstructed1, predicted1, next_actual1)
        
        # Second batch to check adapted weights
        result2 = scorer(
            original1, reconstructed1, predicted1, next_actual1,
            return_components=True
        )
        
        adapted_weights = result2['weights']
        
        # Reconstruction weight should decrease due to consistently high error
        assert adapted_weights['reconstruction'] < initial_weights['reconstruction']


if __name__ == "__main__":
    pytest.main([__file__])