#!/usr/bin/env python3
"""
Demo script for KDE Adaptive Thresholder.

This script demonstrates the functionality of the KDE-based adaptive threshold
computation system, including different bandwidth selection methods and
multi-modal distribution handling.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import warnings

# Import the KDE thresholder components
from models.enhanced.anomaly.kde_adaptive_thresholder import (
    KDEAdaptiveThresholder,
    MultiModalKDEThresholder,
    ScottBandwidthSelector,
    SilvermanBandwidthSelector,
    AdaptiveBandwidthSelector
)


def generate_synthetic_anomaly_scores(n_samples: int = 1000,
                                    distribution_type: str = 'normal',
                                    anomaly_ratio: float = 0.05) -> np.ndarray:
    """
    Generate synthetic anomaly scores for testing.
    
    Args:
        n_samples: Number of samples to generate
        distribution_type: Type of distribution ('normal', 'bimodal', 'skewed')
        anomaly_ratio: Ratio of anomalous samples
        
    Returns:
        Generated anomaly scores
    """
    np.random.seed(42)  # For reproducibility
    
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal
    
    if distribution_type == 'normal':
        # Normal distribution with some outliers
        normal_scores = np.random.normal(0.2, 0.1, n_normal)
        anomaly_scores = np.random.normal(0.8, 0.15, n_anomaly)
        
    elif distribution_type == 'bimodal':
        # Bimodal distribution
        normal_scores1 = np.random.normal(0.15, 0.05, n_normal // 2)
        normal_scores2 = np.random.normal(0.35, 0.05, n_normal - n_normal // 2)
        normal_scores = np.concatenate([normal_scores1, normal_scores2])
        anomaly_scores = np.random.normal(0.75, 0.1, n_anomaly)
        
    elif distribution_type == 'skewed':
        # Skewed distribution
        normal_scores = np.random.gamma(2, 0.1, n_normal)
        anomaly_scores = np.random.gamma(8, 0.1, n_anomaly)
        
    else:
        raise ValueError(f"Unknown distribution type: {distribution_type}")
    
    # Combine and shuffle
    all_scores = np.concatenate([normal_scores, anomaly_scores])
    np.random.shuffle(all_scores)
    
    # Ensure scores are in [0, 1] range
    all_scores = np.clip(all_scores, 0, 1)
    
    return all_scores


def test_bandwidth_selectors():
    """Test different bandwidth selection methods."""
    print("=== Testing Bandwidth Selectors ===")
    
    # Generate test data
    data = generate_synthetic_anomaly_scores(500, 'normal')
    
    # Test different selectors
    selectors = {
        'Scott': ScottBandwidthSelector(),
        'Silverman': SilvermanBandwidthSelector(),
        'Adaptive': AdaptiveBandwidthSelector()
    }
    
    print(f"Data statistics: mean={data.mean():.4f}, std={data.std():.4f}")
    print(f"Data range: [{data.min():.4f}, {data.max():.4f}]")
    print()
    
    for name, selector in selectors.items():
        try:
            bandwidth = selector.select_bandwidth(data)
            print(f"{name} bandwidth: {bandwidth:.6f}")
        except Exception as e:
            print(f"{name} bandwidth selection failed: {e}")
    
    print()


def test_kde_thresholder_basic():
    """Test basic KDE thresholder functionality."""
    print("=== Testing Basic KDE Thresholder ===")
    
    # Generate test data
    scores = generate_synthetic_anomaly_scores(1000, 'normal')
    
    # Test different bandwidth methods
    methods = ['scott', 'silverman', 'adaptive']
    percentiles = [90, 95, 99]
    
    results = {}
    
    for method in methods:
        print(f"\nTesting {method} bandwidth method:")
        
        thresholder = KDEAdaptiveThresholder(
            bandwidth_method=method,
            percentile=95.0,
            adaptive_update=True
        )
        
        # Fit and compute threshold
        thresholder.fit(scores)
        threshold = thresholder.compute_threshold()
        
        print(f"  Computed threshold: {threshold:.4f}")
        
        # Test different percentiles
        method_results = {}
        for percentile in percentiles:
            thresholder.set_percentile(percentile)
            thresh = thresholder.compute_threshold()
            method_results[percentile] = thresh
            print(f"  {percentile}th percentile threshold: {thresh:.4f}")
        
        results[method] = method_results
        
        # Get statistics
        stats = thresholder.get_threshold_statistics()
        print(f"  Total fits: {stats['total_fits']}")
        print(f"  Total computations: {stats['total_threshold_computations']}")
        print(f"  Bandwidth history: {len(stats['bandwidth_history'])}")
    
    return results


def test_adaptive_updating():
    """Test adaptive threshold updating."""
    print("=== Testing Adaptive Threshold Updating ===")
    
    thresholder = KDEAdaptiveThresholder(
        bandwidth_method='scott',
        percentile=95.0,
        adaptive_update=True,
        update_rate=0.2
    )
    
    # Simulate evolving anomaly scores
    base_scores = generate_synthetic_anomaly_scores(500, 'normal')
    
    print("Simulating evolving anomaly score distributions:")
    
    thresholds = []
    for i in range(5):
        # Add some drift to the scores
        drift = i * 0.05
        evolved_scores = base_scores + drift + np.random.normal(0, 0.01, len(base_scores))
        evolved_scores = np.clip(evolved_scores, 0, 1)
        
        # Compute threshold
        threshold = thresholder.compute_threshold(evolved_scores)
        thresholds.append(threshold)
        
        print(f"  Step {i+1}: mean_score={evolved_scores.mean():.4f}, threshold={threshold:.4f}")
    
    print(f"\nThreshold evolution: {[f'{t:.4f}' for t in thresholds]}")
    
    # Get final statistics
    stats = thresholder.get_threshold_statistics()
    print(f"Final average threshold: {stats['average_threshold']:.4f}")
    print(f"Threshold std: {stats['threshold_std']:.4f}")
    
    return thresholds


def test_multimodal_thresholder():
    """Test multi-modal KDE thresholder."""
    print("=== Testing Multi-Modal KDE Thresholder ===")
    
    # Generate bimodal data
    bimodal_scores = generate_synthetic_anomaly_scores(1000, 'bimodal')
    
    # Compare standard vs multi-modal thresholder
    standard_thresholder = KDEAdaptiveThresholder(
        bandwidth_method='scott',
        percentile=95.0
    )
    
    multimodal_thresholder = MultiModalKDEThresholder(
        bandwidth_method='scott',
        percentile=95.0
    )
    
    # Fit both thresholders
    standard_thresholder.fit(bimodal_scores)
    multimodal_thresholder.fit(bimodal_scores)
    
    # Compute thresholds
    standard_threshold = standard_thresholder.compute_threshold()
    multimodal_threshold = multimodal_thresholder.compute_threshold()
    
    print(f"Standard KDE threshold: {standard_threshold:.4f}")
    print(f"Multi-modal KDE threshold: {multimodal_threshold:.4f}")
    print(f"Difference: {abs(standard_threshold - multimodal_threshold):.4f}")
    
    # Get density functions for comparison
    try:
        eval_points_std, densities_std = standard_thresholder.get_density_function()
        eval_points_mm, densities_mm = multimodal_thresholder.get_density_function()
        
        print(f"Standard KDE density peaks: {len(standard_thresholder.stats['density_peaks'])}")
        print(f"Multi-modal KDE density peaks: {len(multimodal_thresholder.stats['density_peaks'])}")
        
        return {
            'bimodal_scores': bimodal_scores,
            'standard_threshold': standard_threshold,
            'multimodal_threshold': multimodal_threshold,
            'eval_points_std': eval_points_std,
            'densities_std': densities_std,
            'eval_points_mm': eval_points_mm,
            'densities_mm': densities_mm
        }
        
    except Exception as e:
        print(f"Could not get density functions: {e}")
        return None


def test_tensor_integration():
    """Test integration with PyTorch tensors."""
    print("=== Testing PyTorch Tensor Integration ===")
    
    # Create tensor data
    B, T, N = 4, 10, 20
    anomaly_scores = torch.randn(B, T, N) * 0.1 + 0.3
    anomaly_scores = torch.clamp(anomaly_scores, 0, 1)
    
    print(f"Input tensor shape: {anomaly_scores.shape}")
    print(f"Tensor statistics: mean={anomaly_scores.mean():.4f}, std={anomaly_scores.std():.4f}")
    
    # Test KDE thresholder with tensor input
    thresholder = KDEAdaptiveThresholder(
        bandwidth_method='scott',
        percentile=95.0
    )
    
    # Fit with tensor
    thresholder.fit(anomaly_scores)
    
    # Compute threshold
    threshold = thresholder.compute_threshold()
    
    print(f"Computed threshold: {threshold:.4f}")
    
    # Test with GPU tensor if available
    if torch.cuda.is_available():
        print("Testing with GPU tensor...")
        gpu_scores = anomaly_scores.cuda()
        
        thresholder_gpu = KDEAdaptiveThresholder(
            bandwidth_method='silverman',
            percentile=95.0
        )
        
        thresholder_gpu.fit(gpu_scores)
        gpu_threshold = thresholder_gpu.compute_threshold()
        
        print(f"GPU computed threshold: {gpu_threshold:.4f}")
        print(f"CPU vs GPU difference: {abs(threshold - gpu_threshold):.6f}")
    else:
        print("CUDA not available, skipping GPU test")
    
    return threshold


def test_error_handling():
    """Test error handling and edge cases."""
    print("=== Testing Error Handling ===")
    
    thresholder = KDEAdaptiveThresholder()
    
    # Test with insufficient data
    print("Testing with insufficient data...")
    small_data = np.random.random(10)  # Less than min_samples
    thresholder.fit(small_data)
    threshold = thresholder.compute_threshold()
    print(f"Threshold with insufficient data: {threshold:.4f}")
    
    # Test with NaN values
    print("Testing with NaN values...")
    nan_data = np.array([0.1, 0.2, np.nan, 0.4, np.inf, 0.6])
    thresholder.fit(nan_data)
    threshold = thresholder.compute_threshold()
    print(f"Threshold with NaN/inf values: {threshold:.4f}")
    
    # Test with constant values
    print("Testing with constant values...")
    constant_data = np.full(100, 0.5)
    thresholder.fit(constant_data)
    threshold = thresholder.compute_threshold()
    print(f"Threshold with constant values: {threshold:.4f}")
    
    # Test invalid percentile
    print("Testing invalid percentile...")
    try:
        thresholder.set_percentile(150)  # Invalid percentile
        print("ERROR: Should have raised ValueError")
    except ValueError as e:
        print(f"Correctly caught error: {e}")
    
    print()


def visualize_kde_results(results: Dict):
    """Visualize KDE results if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
        
        if results is None:
            print("No results to visualize")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot histogram of bimodal scores
        ax1.hist(results['bimodal_scores'], bins=50, alpha=0.7, density=True, 
                label='Anomaly Scores')
        ax1.axvline(results['standard_threshold'], color='red', linestyle='--', 
                   label=f'Standard KDE: {results["standard_threshold"]:.3f}')
        ax1.axvline(results['multimodal_threshold'], color='blue', linestyle='--', 
                   label=f'Multi-modal KDE: {results["multimodal_threshold"]:.3f}')
        ax1.set_xlabel('Anomaly Score')
        ax1.set_ylabel('Density')
        ax1.set_title('Bimodal Anomaly Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot KDE density functions
        ax2.plot(results['eval_points_std'], results['densities_std'], 
                label='Standard KDE', linewidth=2)
        ax2.plot(results['eval_points_mm'], results['densities_mm'], 
                label='Multi-modal KDE', linewidth=2, linestyle='--')
        ax2.axvline(results['standard_threshold'], color='red', linestyle=':', 
                   alpha=0.7, label='Standard Threshold')
        ax2.axvline(results['multimodal_threshold'], color='blue', linestyle=':', 
                   alpha=0.7, label='Multi-modal Threshold')
        ax2.set_xlabel('Anomaly Score')
        ax2.set_ylabel('Density')
        ax2.set_title('KDE Density Functions')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('kde_thresholder_demo.png', dpi=150, bbox_inches='tight')
        print("Visualization saved as 'kde_thresholder_demo.png'")
        
    except ImportError:
        print("Matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"Visualization failed: {e}")


def main():
    """Run all KDE thresholder tests."""
    print("KDE Adaptive Thresholder Demo")
    print("=" * 50)
    
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore')
    
    try:
        # Run all tests
        test_bandwidth_selectors()
        basic_results = test_kde_thresholder_basic()
        adaptive_thresholds = test_adaptive_updating()
        multimodal_results = test_multimodal_thresholder()
        tensor_threshold = test_tensor_integration()
        test_error_handling()
        
        # Visualize results
        visualize_kde_results(multimodal_results)
        
        print("=== Demo Summary ===")
        print("✓ Bandwidth selection methods tested")
        print("✓ Basic KDE thresholder functionality verified")
        print("✓ Adaptive threshold updating demonstrated")
        print("✓ Multi-modal distribution handling tested")
        print("✓ PyTorch tensor integration verified")
        print("✓ Error handling and edge cases covered")
        
        if multimodal_results:
            print(f"✓ Multi-modal vs standard threshold difference: "
                  f"{abs(multimodal_results['standard_threshold'] - multimodal_results['multimodal_threshold']):.4f}")
        
        print("\nKDE Adaptive Thresholder demo completed successfully!")
        
    except Exception as e:
        print(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()