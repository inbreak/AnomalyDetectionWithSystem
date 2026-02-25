"""
Unit tests for KDE Adaptive Thresholder.

This module contains comprehensive unit tests for the KDE-based adaptive
threshold computation system, including bandwidth selection, threshold
computation, and multi-modal distribution handling.
"""

import unittest
import numpy as np
import torch
import warnings
from unittest.mock import patch, MagicMock

# Import components to test
from models.enhanced.anomaly.kde_adaptive_thresholder import (
    KDEAdaptiveThresholder,
    MultiModalKDEThresholder,
    ScottBandwidthSelector,
    SilvermanBandwidthSelector,
    AdaptiveBandwidthSelector
)


class TestBandwidthSelectors(unittest.TestCase):
    """Test bandwidth selection methods."""
    
    def setUp(self):
        """Set up test data."""
        np.random.seed(42)
        self.test_data = np.random.normal(0.5, 0.1, 100)
        self.constant_data = np.full(50, 0.5)
        self.small_data = np.array([0.1, 0.2, 0.3])
    
    def test_scott_bandwidth_selector(self):
        """Test Scott's bandwidth selection rule."""
        selector = ScottBandwidthSelector()
        
        # Test with normal data
        bandwidth = selector.select_bandwidth(self.test_data)
        self.assertIsInstance(bandwidth, float)
        self.assertGreater(bandwidth, 0)
        
        # Test with constant data
        bandwidth_const = selector.select_bandwidth(self.constant_data)
        self.assertGreater(bandwidth_const, 0)  # Should use minimum bandwidth
        
        # Test with small data
        bandwidth_small = selector.select_bandwidth(self.small_data)
        self.assertGreater(bandwidth_small, 0)
    
    def test_silverman_bandwidth_selector(self):
        """Test Silverman's bandwidth selection rule."""
        selector = SilvermanBandwidthSelector()
        
        # Test with normal data
        bandwidth = selector.select_bandwidth(self.test_data)
        self.assertIsInstance(bandwidth, float)
        self.assertGreater(bandwidth, 0)
        
        # Test with constant data
        bandwidth_const = selector.select_bandwidth(self.constant_data)
        self.assertGreater(bandwidth_const, 0)
    
    def test_adaptive_bandwidth_selector(self):
        """Test adaptive bandwidth selection with cross-validation."""
        selector = AdaptiveBandwidthSelector(cv_folds=3)
        
        # Test with normal data
        bandwidth = selector.select_bandwidth(self.test_data)
        self.assertIsInstance(bandwidth, float)
        self.assertGreater(bandwidth, 0)
        
        # Test fallback when sklearn not available
        with patch('models.enhanced.anomaly.kde_adaptive_thresholder.HAS_SKLEARN', False):
            selector_fallback = AdaptiveBandwidthSelector()
            bandwidth_fallback = selector_fallback.select_bandwidth(self.test_data)
            self.assertGreater(bandwidth_fallback, 0)


class TestKDEAdaptiveThresholder(unittest.TestCase):
    """Test KDE adaptive thresholder functionality."""
    
    def setUp(self):
        """Set up test data and thresholder."""
        np.random.seed(42)
        self.normal_scores = np.random.normal(0.3, 0.1, 500)
        self.normal_scores = np.clip(self.normal_scores, 0, 1)
        
        self.bimodal_scores = np.concatenate([
            np.random.normal(0.2, 0.05, 250),
            np.random.normal(0.7, 0.05, 250)
        ])
        self.bimodal_scores = np.clip(self.bimodal_scores, 0, 1)
        
        self.thresholder = KDEAdaptiveThresholder(
            bandwidth_method='scott',
            percentile=95.0,
            adaptive_update=True
        )
    
    def test_initialization(self):
        """Test thresholder initialization."""
        # Test default initialization
        thresholder = KDEAdaptiveThresholder()
        self.assertEqual(thresholder.bandwidth_method, 'scott')
        self.assertEqual(thresholder.percentile, 95.0)
        self.assertTrue(thresholder.adaptive_update)
        
        # Test custom initialization
        custom_thresholder = KDEAdaptiveThresholder(
            bandwidth_method='silverman',
            percentile=90.0,
            adaptive_update=False,
            min_samples=100
        )
        self.assertEqual(custom_thresholder.bandwidth_method, 'silverman')
        self.assertEqual(custom_thresholder.percentile, 90.0)
        self.assertFalse(custom_thresholder.adaptive_update)
        self.assertEqual(custom_thresholder.min_samples, 100)
    
    def test_fit_with_numpy_array(self):
        """Test fitting with numpy array."""
        self.thresholder.fit(self.normal_scores)
        
        # Check that KDE model was fitted
        self.assertIsNotNone(self.thresholder.kde_model)
        self.assertIsNotNone(self.thresholder.fitted_data_range)
        
        # Check statistics
        stats = self.thresholder.get_threshold_statistics()
        self.assertEqual(stats['total_fits'], 1)
        self.assertTrue(stats['kde_fitted'])
    
    def test_fit_with_torch_tensor(self):
        """Test fitting with PyTorch tensor."""
        tensor_scores = torch.tensor(self.normal_scores, dtype=torch.float32)
        self.thresholder.fit(tensor_scores)
        
        self.assertIsNotNone(self.thresholder.kde_model)
        
        # Test with multi-dimensional tensor
        tensor_3d = torch.randn(4, 10, 20) * 0.1 + 0.3
        tensor_3d = torch.clamp(tensor_3d, 0, 1)
        self.thresholder.fit(tensor_3d)
        
        self.assertIsNotNone(self.thresholder.kde_model)
    
    def test_compute_threshold_basic(self):
        """Test basic threshold computation."""
        self.thresholder.fit(self.normal_scores)
        threshold = self.thresholder.compute_threshold()
        
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)
        self.assertLess(threshold, 1)
        
        # Threshold should be around 95th percentile
        expected_threshold = np.percentile(self.normal_scores, 95)
        self.assertAlmostEqual(threshold, expected_threshold, delta=0.1)
    
    def test_compute_threshold_without_fit(self):
        """Test threshold computation without fitting."""
        # Should use fallback threshold
        threshold = self.thresholder.compute_threshold(self.normal_scores)
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)
    
    def test_adaptive_threshold_updating(self):
        """Test adaptive threshold updating."""
        # Initial fit
        self.thresholder.fit(self.normal_scores)
        initial_threshold = self.thresholder.compute_threshold()
        
        # Update with new scores
        new_scores = self.normal_scores + 0.1  # Shift distribution
        new_scores = np.clip(new_scores, 0, 1)
        
        updated_threshold = self.thresholder.compute_threshold(new_scores, adaptive=True)
        
        # Threshold should have changed
        self.assertNotEqual(initial_threshold, updated_threshold)
        
        # Check threshold history
        self.assertEqual(len(self.thresholder.threshold_history), 2)
    
    def test_percentile_setting(self):
        """Test percentile setting and validation."""
        # Test valid percentile
        self.thresholder.set_percentile(90.0)
        self.assertEqual(self.thresholder.percentile, 90.0)
        
        # Test invalid percentile
        with self.assertRaises(ValueError):
            self.thresholder.set_percentile(150.0)
        
        with self.assertRaises(ValueError):
            self.thresholder.set_percentile(-10.0)
    
    def test_bandwidth_method_setting(self):
        """Test bandwidth method setting."""
        # Test valid methods
        for method in ['scott', 'silverman', 'adaptive']:
            self.thresholder.set_bandwidth_method(method)
            self.assertEqual(self.thresholder.bandwidth_method, method)
        
        # Test invalid method (should warn but not fail)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.thresholder.set_bandwidth_method('invalid_method')
            self.assertTrue(len(w) > 0)
    
    def test_error_handling_insufficient_data(self):
        """Test handling of insufficient data."""
        small_data = np.array([0.1, 0.2])  # Less than min_samples
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.thresholder.fit(small_data)
            self.assertTrue(len(w) > 0)  # Should warn about insufficient data
    
    def test_error_handling_nan_values(self):
        """Test handling of NaN and infinite values."""
        bad_data = np.array([0.1, 0.2, np.nan, 0.4, np.inf, 0.6])
        
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            self.thresholder.fit(bad_data)
            threshold = self.thresholder.compute_threshold()
            
            # Should still compute a threshold
            self.assertIsInstance(threshold, float)
            self.assertTrue(np.isfinite(threshold))
    
    def test_error_handling_all_nan(self):
        """Test handling when all values are NaN."""
        all_nan_data = np.array([np.nan, np.nan, np.nan])
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.thresholder.fit(all_nan_data)
            self.assertTrue(len(w) > 0)  # Should warn
    
    def test_get_density_function(self):
        """Test density function retrieval."""
        self.thresholder.fit(self.normal_scores)
        
        # Test with default evaluation points
        eval_points, densities = self.thresholder.get_density_function()
        
        self.assertIsInstance(eval_points, np.ndarray)
        self.assertIsInstance(densities, np.ndarray)
        self.assertEqual(len(eval_points), len(densities))
        self.assertTrue(np.all(densities >= 0))  # Densities should be non-negative
        
        # Test with custom evaluation points
        custom_points = np.linspace(0, 1, 50)
        eval_points_custom, densities_custom = self.thresholder.get_density_function(custom_points)
        
        self.assertEqual(len(eval_points_custom), 50)
        self.assertEqual(len(densities_custom), 50)
    
    def test_get_density_function_not_fitted(self):
        """Test density function retrieval when not fitted."""
        with self.assertRaises(ValueError):
            self.thresholder.get_density_function()
    
    def test_statistics_tracking(self):
        """Test statistics tracking."""
        # Initial statistics
        stats = self.thresholder.get_threshold_statistics()
        self.assertEqual(stats['total_fits'], 0)
        self.assertEqual(stats['total_threshold_computations'], 0)
        
        # After fitting and computing threshold
        self.thresholder.fit(self.normal_scores)
        threshold = self.thresholder.compute_threshold()
        
        stats = self.thresholder.get_threshold_statistics()
        self.assertEqual(stats['total_fits'], 1)
        self.assertEqual(stats['total_threshold_computations'], 1)
        self.assertEqual(stats['current_threshold'], threshold)
        self.assertTrue(stats['kde_fitted'])
    
    def test_reset_functionality(self):
        """Test reset functionality."""
        # Fit and compute threshold
        self.thresholder.fit(self.normal_scores)
        self.thresholder.compute_threshold()
        
        # Verify state before reset
        self.assertIsNotNone(self.thresholder.kde_model)
        self.assertGreater(len(self.thresholder.threshold_history), 0)
        
        # Reset
        self.thresholder.reset()
        
        # Verify state after reset
        self.assertIsNone(self.thresholder.kde_model)
        self.assertEqual(len(self.thresholder.threshold_history), 0)
        self.assertEqual(len(self.thresholder.score_history), 0)
        self.assertIsNone(self.thresholder.current_threshold)
        
        stats = self.thresholder.get_threshold_statistics()
        self.assertEqual(stats['total_fits'], 0)
        self.assertEqual(stats['total_threshold_computations'], 0)


class TestMultiModalKDEThresholder(unittest.TestCase):
    """Test multi-modal KDE thresholder functionality."""
    
    def setUp(self):
        """Set up test data and thresholder."""
        np.random.seed(42)
        
        # Create clearly bimodal data
        self.bimodal_scores = np.concatenate([
            np.random.normal(0.2, 0.03, 300),  # First mode
            np.random.normal(0.7, 0.03, 300)   # Second mode
        ])
        self.bimodal_scores = np.clip(self.bimodal_scores, 0, 1)
        
        # Create unimodal data for comparison
        self.unimodal_scores = np.random.normal(0.4, 0.1, 600)
        self.unimodal_scores = np.clip(self.unimodal_scores, 0, 1)
        
        self.multimodal_thresholder = MultiModalKDEThresholder(
            bandwidth_method='scott',
            percentile=95.0
        )
    
    def test_mode_detection(self):
        """Test mode detection functionality."""
        # Fit with bimodal data
        self.multimodal_thresholder.fit(self.bimodal_scores)
        
        # Get density function to analyze modes
        eval_points, densities = self.multimodal_thresholder.get_density_function()
        
        # Detect modes using internal method
        modes = self.multimodal_thresholder._detect_modes(eval_points, densities)
        
        # Should detect multiple modes for bimodal data
        self.assertGreater(len(modes), 1, "Should detect multiple modes in bimodal data")
        
        # Modes should be reasonably separated
        if len(modes) >= 2:
            mode_separation = abs(modes[1] - modes[0])
            self.assertGreater(mode_separation, 0.1, "Modes should be well separated")
    
    def test_valley_detection(self):
        """Test valley detection between modes."""
        self.multimodal_thresholder.fit(self.bimodal_scores)
        eval_points, densities = self.multimodal_thresholder.get_density_function()
        
        modes = self.multimodal_thresholder._detect_modes(eval_points, densities)
        
        if len(modes) >= 2:
            valleys = self.multimodal_thresholder._find_valleys_between_modes(
                eval_points, densities, modes
            )
            
            # Should find valleys between modes
            self.assertGreater(len(valleys), 0, "Should find valleys between modes")
            
            # Valleys should be between modes
            for valley in valleys:
                self.assertGreater(valley, min(modes))
                self.assertLess(valley, max(modes))
    
    def test_multimodal_vs_standard_threshold(self):
        """Test difference between multi-modal and standard thresholding."""
        # Standard thresholder
        standard_thresholder = KDEAdaptiveThresholder(
            bandwidth_method='scott',
            percentile=95.0
        )
        
        # Fit both with bimodal data
        standard_thresholder.fit(self.bimodal_scores)
        self.multimodal_thresholder.fit(self.bimodal_scores)
        
        # Compute thresholds
        standard_threshold = standard_thresholder.compute_threshold()
        multimodal_threshold = self.multimodal_thresholder.compute_threshold()
        
        # Both should be valid thresholds
        self.assertIsInstance(standard_threshold, float)
        self.assertIsInstance(multimodal_threshold, float)
        self.assertGreater(standard_threshold, 0)
        self.assertGreater(multimodal_threshold, 0)
        
        # For clearly bimodal data, thresholds might differ
        # (This is not always guaranteed, depends on the specific distribution)
        print(f"Standard threshold: {standard_threshold:.4f}")
        print(f"Multi-modal threshold: {multimodal_threshold:.4f}")
    
    def test_unimodal_fallback(self):
        """Test fallback to standard method for unimodal data."""
        # Fit with unimodal data
        self.multimodal_thresholder.fit(self.unimodal_scores)
        
        # Should fall back to standard method
        threshold = self.multimodal_thresholder.compute_threshold()
        
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)
        self.assertLess(threshold, 1)


class TestKDEThresholderIntegration(unittest.TestCase):
    """Test integration scenarios and edge cases."""
    
    def test_sklearn_availability_fallback(self):
        """Test fallback behavior when sklearn is not available."""
        # Mock sklearn unavailability
        with patch('models.enhanced.anomaly.kde_adaptive_thresholder.HAS_SKLEARN', False):
            thresholder = KDEAdaptiveThresholder(bandwidth_method='adaptive')
            
            # Should still work with fallback implementation
            test_data = np.random.normal(0.5, 0.1, 100)
            thresholder.fit(test_data)
            threshold = thresholder.compute_threshold()
            
            self.assertIsInstance(threshold, float)
            self.assertGreater(threshold, 0)
    
    def test_gpu_tensor_compatibility(self):
        """Test compatibility with GPU tensors."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        
        # Create GPU tensor
        gpu_scores = torch.randn(100, 50, 20, device='cuda') * 0.1 + 0.3
        gpu_scores = torch.clamp(gpu_scores, 0, 1)
        
        thresholder = KDEAdaptiveThresholder()
        
        # Should handle GPU tensor (will be moved to CPU internally)
        thresholder.fit(gpu_scores)
        threshold = thresholder.compute_threshold()
        
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)
    
    def test_large_data_handling(self):
        """Test handling of large datasets."""
        # Create large dataset
        large_data = np.random.normal(0.4, 0.15, 10000)
        large_data = np.clip(large_data, 0, 1)
        
        thresholder = KDEAdaptiveThresholder(bandwidth_method='scott')
        
        # Should handle large data efficiently
        thresholder.fit(large_data)
        threshold = thresholder.compute_threshold()
        
        self.assertIsInstance(threshold, float)
        self.assertGreater(threshold, 0)
        
        # Statistics should be reasonable
        stats = thresholder.get_threshold_statistics()
        self.assertEqual(stats['total_fits'], 1)
    
    def test_extreme_distributions(self):
        """Test with extreme score distributions."""
        # Test with scores near 0
        near_zero_scores = np.random.exponential(0.01, 500)
        near_zero_scores = np.clip(near_zero_scores, 0, 0.1)
        
        thresholder = KDEAdaptiveThresholder()
        thresholder.fit(near_zero_scores)
        threshold = thresholder.compute_threshold()
        
        self.assertGreater(threshold, 0)
        self.assertLess(threshold, 1)
        
        # Test with scores near 1
        near_one_scores = 1.0 - np.random.exponential(0.01, 500)
        near_one_scores = np.clip(near_one_scores, 0.9, 1.0)
        
        thresholder.fit(near_one_scores)
        threshold = thresholder.compute_threshold()
        
        self.assertGreater(threshold, 0)
        self.assertLess(threshold, 1)


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)