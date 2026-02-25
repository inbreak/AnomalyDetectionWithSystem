"""
KDE Adaptive Thresholder for THeGraL-AD Model.

This module implements the paper-compliant KDE-based adaptive threshold computation
according to formulas 17-18, providing dynamic threshold adjustment based on
kernel density estimation of anomaly score distributions.

Requirements: FR-4.3, 3.3.3
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Union, Tuple
import warnings
from abc import ABC, abstractmethod
from scipy import stats
from scipy.optimize import minimize_scalar

try:
    from sklearn.neighbors import KernelDensity
    from sklearn.model_selection import GridSearchCV
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    warnings.warn("sklearn not available, using fallback KDE implementation")


class BandwidthSelector(ABC):
    """Abstract base class for bandwidth selection methods."""
    
    @abstractmethod
    def select_bandwidth(self, data: np.ndarray) -> float:
        """Select optimal bandwidth for given data."""
        pass


class ScottBandwidthSelector(BandwidthSelector):
    """Scott's rule for bandwidth selection."""
    
    def select_bandwidth(self, data: np.ndarray) -> float:
        """
        Scott's rule: h = n^(-1/(d+4)) * σ
        For 1D data: h = n^(-1/5) * σ
        
        Args:
            data: Input data array
            
        Returns:
            Optimal bandwidth according to Scott's rule
        """
        n = len(data)
        sigma = np.std(data, ddof=1)
        
        # Scott's rule for 1D data
        bandwidth = sigma * (n ** (-1/5))
        
        # Ensure minimum bandwidth to avoid numerical issues
        data_range = np.max(data) - np.min(data)
        min_bandwidth = max(data_range / 100, 1e-6)  # Ensure non-zero minimum
        
        # Handle constant data case
        if sigma == 0 or bandwidth == 0:
            bandwidth = min_bandwidth
        
        return max(bandwidth, min_bandwidth)


class SilvermanBandwidthSelector(BandwidthSelector):
    """Silverman's rule for bandwidth selection."""
    
    def select_bandwidth(self, data: np.ndarray) -> float:
        """
        Silverman's rule: h = 0.9 * min(σ, IQR/1.34) * n^(-1/5)
        
        Args:
            data: Input data array
            
        Returns:
            Optimal bandwidth according to Silverman's rule
        """
        n = len(data)
        sigma = np.std(data, ddof=1)
        
        # Interquartile range
        q75, q25 = np.percentile(data, [75, 25])
        iqr = q75 - q25
        
        # Silverman's rule
        scale = min(sigma, iqr / 1.34)
        bandwidth = 0.9 * scale * (n ** (-1/5))
        
        # Ensure minimum bandwidth
        data_range = np.max(data) - np.min(data)
        min_bandwidth = max(data_range / 100, 1e-6)  # Ensure non-zero minimum
        
        # Handle constant data case
        if scale == 0 or bandwidth == 0:
            bandwidth = min_bandwidth
        
        return max(bandwidth, min_bandwidth)


class AdaptiveBandwidthSelector(BandwidthSelector):
    """Adaptive bandwidth selection using cross-validation."""
    
    def __init__(self, cv_folds: int = 5):
        """
        Initialize adaptive bandwidth selector.
        
        Args:
            cv_folds: Number of cross-validation folds
        """
        self.cv_folds = cv_folds
    
    def select_bandwidth(self, data: np.ndarray) -> float:
        """
        Select bandwidth using cross-validation.
        
        Args:
            data: Input data array
            
        Returns:
            Optimal bandwidth from cross-validation
        """
        if not HAS_SKLEARN:
            # Fallback to Scott's rule
            return ScottBandwidthSelector().select_bandwidth(data)
        
        # Generate bandwidth candidates
        scott_bw = ScottBandwidthSelector().select_bandwidth(data)
        silverman_bw = SilvermanBandwidthSelector().select_bandwidth(data)
        
        # Create bandwidth grid around Scott and Silverman estimates
        bw_min = min(scott_bw, silverman_bw) * 0.5
        bw_max = max(scott_bw, silverman_bw) * 2.0
        bandwidths = np.logspace(np.log10(bw_min), np.log10(bw_max), 10)
        
        try:
            # Use GridSearchCV for bandwidth selection
            kde = KernelDensity(kernel='gaussian')
            grid = GridSearchCV(kde, {'bandwidth': bandwidths}, cv=self.cv_folds)
            grid.fit(data.reshape(-1, 1))
            return grid.best_params_['bandwidth']
        except Exception as e:
            warnings.warn(f"Adaptive bandwidth selection failed: {e}, using Scott's rule")
            return scott_bw


class KDEAdaptiveThresholder:
    """
    KDE-based adaptive threshold computation according to formulas 17-18.
    
    This thresholder implements kernel density estimation for anomaly score
    distributions and computes adaptive thresholds based on density characteristics.
    The implementation supports multiple bandwidth selection methods and dynamic
    threshold adjustment strategies.
    
    Key Features:
    - Kernel density estimation for score distribution modeling
    - Multiple bandwidth selection methods (Scott, Silverman, Adaptive)
    - Dynamic threshold adjustment based on score evolution
    - Robust handling of edge cases and numerical stability
    - Support for different percentile strategies
    """
    
    def __init__(self,
                 bandwidth_method: str = 'scott',
                 percentile: float = 95.0,
                 kernel: str = 'gaussian',
                 adaptive_update: bool = True,
                 min_samples: int = 50,
                 update_rate: float = 0.1):
        """
        Initialize KDE adaptive thresholder.
        
        Args:
            bandwidth_method: Bandwidth selection method ('scott', 'silverman', 'adaptive')
            percentile: Percentile for threshold computation (0-100)
            kernel: Kernel type for KDE ('gaussian', 'tophat', 'epanechnikov')
            adaptive_update: Whether to enable adaptive threshold updates
            min_samples: Minimum samples required for KDE computation
            update_rate: Rate for adaptive threshold updates (0-1)
        """
        self.bandwidth_method = bandwidth_method
        self.percentile = percentile
        self.kernel = kernel
        self.adaptive_update = adaptive_update
        self.min_samples = min_samples
        self.update_rate = update_rate
        
        # Initialize bandwidth selector
        self.bandwidth_selector = self._create_bandwidth_selector()
        
        # Threshold history for adaptive updates
        self.threshold_history = []
        self.score_history = []
        self.current_threshold = None
        
        # KDE model storage
        self.kde_model = None
        self.fitted_data_range = None
        
        # Statistics tracking
        self.stats = {
            'total_fits': 0,
            'total_threshold_computations': 0,
            'average_threshold': 0.0,
            'threshold_std': 0.0,
            'bandwidth_history': [],
            'density_peaks': [],
            'density_valleys': []
        }
    
    def _create_bandwidth_selector(self) -> BandwidthSelector:
        """Create appropriate bandwidth selector based on method."""
        if self.bandwidth_method == 'scott':
            return ScottBandwidthSelector()
        elif self.bandwidth_method == 'silverman':
            return SilvermanBandwidthSelector()
        elif self.bandwidth_method == 'adaptive':
            return AdaptiveBandwidthSelector()
        else:
            warnings.warn(f"Unknown bandwidth method: {self.bandwidth_method}, using Scott's rule")
            return ScottBandwidthSelector()
    
    def fit(self, anomaly_scores: Union[torch.Tensor, np.ndarray]) -> None:
        """
        Fit KDE model to anomaly scores.
        
        Args:
            anomaly_scores: Anomaly scores for fitting [B, T, N] or flattened array
        """
        # Convert to numpy and flatten
        if isinstance(anomaly_scores, torch.Tensor):
            scores = anomaly_scores.detach().cpu().numpy()
        else:
            scores = anomaly_scores
        
        flat_scores = scores.flatten()
        
        # Remove non-finite values
        finite_mask = np.isfinite(flat_scores)
        if not finite_mask.any():
            warnings.warn("All scores are non-finite, cannot fit KDE")
            return
        
        clean_scores = flat_scores[finite_mask]
        
        # Check minimum sample requirement
        if len(clean_scores) < self.min_samples:
            warnings.warn(f"Insufficient samples for KDE: {len(clean_scores)} < {self.min_samples}")
            return
        
        # Store score history for adaptive updates
        self.score_history.append(clean_scores.copy())
        if len(self.score_history) > 10:  # Keep only recent history
            self.score_history.pop(0)
        
        # Select optimal bandwidth
        bandwidth = self.bandwidth_selector.select_bandwidth(clean_scores)
        self.stats['bandwidth_history'].append(bandwidth)
        
        # Fit KDE model
        self._fit_kde_model(clean_scores, bandwidth)
        
        # Update statistics
        self.stats['total_fits'] += 1
        self._update_density_statistics(clean_scores)
    
    def _fit_kde_model(self, scores: np.ndarray, bandwidth: float) -> None:
        """
        Fit KDE model with given scores and bandwidth.
        
        Args:
            scores: Clean anomaly scores
            bandwidth: Selected bandwidth
        """
        if HAS_SKLEARN:
            # Use sklearn KDE
            self.kde_model = KernelDensity(
                kernel=self.kernel,
                bandwidth=bandwidth
            )
            self.kde_model.fit(scores.reshape(-1, 1))
        else:
            # Use scipy stats for fallback KDE
            self.kde_model = stats.gaussian_kde(scores, bw_method=bandwidth)
        
        # Store data range for evaluation
        self.fitted_data_range = (scores.min(), scores.max())
    
    def compute_threshold(self,
                         scores: Optional[Union[torch.Tensor, np.ndarray]] = None,
                         adaptive: bool = True) -> float:
        """
        Compute adaptive threshold using KDE according to formulas 17-18.
        
        Formula 17: Density-based threshold computation
        τ = argmin_t { |F(t) - p| } where F(t) is CDF and p is target percentile
        
        Formula 18: Adaptive threshold update
        τ_new = (1-α) * τ_old + α * τ_kde where α is update rate
        
        Args:
            scores: Optional new scores for threshold computation
            adaptive: Whether to use adaptive updating
            
        Returns:
            Computed threshold value
        """
        if scores is not None:
            # Fit KDE with new scores if provided
            self.fit(scores)
        
        if self.kde_model is None:
            warnings.warn("KDE model not fitted, using fallback threshold")
            return self._fallback_threshold(scores)
        
        # Compute KDE-based threshold
        kde_threshold = self._compute_kde_threshold()
        
        # Apply adaptive updating if enabled
        if adaptive and self.adaptive_update and self.current_threshold is not None:
            # Formula 18: Adaptive threshold update
            adaptive_threshold = (
                (1 - self.update_rate) * self.current_threshold +
                self.update_rate * kde_threshold
            )
        else:
            adaptive_threshold = kde_threshold
        
        # Update current threshold and history
        self.current_threshold = adaptive_threshold
        self.threshold_history.append(adaptive_threshold)
        
        # Update statistics
        self.stats['total_threshold_computations'] += 1
        self._update_threshold_statistics()
        
        return adaptive_threshold
    
    def _compute_kde_threshold(self) -> float:
        """
        Compute threshold using KDE according to Formula 17.
        
        Returns:
            KDE-based threshold
        """
        if self.fitted_data_range is None:
            raise ValueError("KDE model not properly fitted")
        
        data_min, data_max = self.fitted_data_range
        
        # Create evaluation grid
        eval_points = np.linspace(data_min, data_max, 1000)
        
        if HAS_SKLEARN:
            # Compute log densities and convert to probabilities
            log_densities = self.kde_model.score_samples(eval_points.reshape(-1, 1))
            densities = np.exp(log_densities)
        else:
            # Use scipy KDE
            densities = self.kde_model(eval_points)
        
        # Compute cumulative distribution function (CDF)
        # Normalize densities to ensure they sum to 1
        densities = densities / np.trapz(densities, eval_points)
        cdf = np.cumsum(densities) * (eval_points[1] - eval_points[0])
        
        # Formula 17: Find threshold where CDF equals target percentile
        target_percentile = self.percentile / 100.0
        
        # Find closest CDF value to target percentile
        cdf_diff = np.abs(cdf - target_percentile)
        threshold_idx = np.argmin(cdf_diff)
        
        threshold = eval_points[threshold_idx]
        
        # Store density analysis results
        self._analyze_density_characteristics(eval_points, densities, threshold)
        
        return float(threshold)
    
    def _analyze_density_characteristics(self,
                                       eval_points: np.ndarray,
                                       densities: np.ndarray,
                                       threshold: float) -> None:
        """
        Analyze density characteristics for statistics.
        
        Args:
            eval_points: Evaluation points
            densities: Density values
            threshold: Computed threshold
        """
        # Find density peaks (local maxima)
        peaks = []
        for i in range(1, len(densities) - 1):
            if densities[i] > densities[i-1] and densities[i] > densities[i+1]:
                peaks.append((eval_points[i], densities[i]))
        
        # Find density valleys (local minima)
        valleys = []
        for i in range(1, len(densities) - 1):
            if densities[i] < densities[i-1] and densities[i] < densities[i+1]:
                valleys.append((eval_points[i], densities[i]))
        
        # Update statistics
        self.stats['density_peaks'] = peaks
        self.stats['density_valleys'] = valleys
    
    def _fallback_threshold(self, scores: Optional[Union[torch.Tensor, np.ndarray]]) -> float:
        """
        Compute fallback threshold when KDE fails.
        
        Args:
            scores: Anomaly scores
            
        Returns:
            Fallback threshold
        """
        if scores is None and len(self.score_history) > 0:
            # Use most recent scores
            scores = self.score_history[-1]
        elif scores is not None:
            # Convert and clean scores
            if isinstance(scores, torch.Tensor):
                scores = scores.detach().cpu().numpy()
            scores = scores.flatten()
            finite_mask = np.isfinite(scores)
            if finite_mask.any():
                scores = scores[finite_mask]
            else:
                return 0.5  # Default fallback
        else:
            return 0.5  # Default fallback
        
        # Use simple percentile-based threshold
        return float(np.percentile(scores, self.percentile))
    
    def _update_threshold_statistics(self) -> None:
        """Update threshold statistics."""
        if len(self.threshold_history) > 0:
            self.stats['average_threshold'] = np.mean(self.threshold_history)
            self.stats['threshold_std'] = np.std(self.threshold_history)
    
    def _update_density_statistics(self, scores: np.ndarray) -> None:
        """Update density-related statistics."""
        # This could include entropy, mode detection, etc.
        pass
    
    def get_threshold_statistics(self) -> Dict:
        """
        Get comprehensive threshold statistics.
        
        Returns:
            Dictionary with threshold statistics
        """
        stats = self.stats.copy()
        
        # Add current state information
        stats.update({
            'current_threshold': self.current_threshold,
            'threshold_history_length': len(self.threshold_history),
            'score_history_length': len(self.score_history),
            'kde_fitted': self.kde_model is not None,
            'bandwidth_method': self.bandwidth_method,
            'percentile': self.percentile,
            'kernel': self.kernel
        })
        
        return stats
    
    def reset(self) -> None:
        """Reset thresholder state."""
        self.threshold_history = []
        self.score_history = []
        self.current_threshold = None
        self.kde_model = None
        self.fitted_data_range = None
        
        # Reset statistics
        self.stats = {
            'total_fits': 0,
            'total_threshold_computations': 0,
            'average_threshold': 0.0,
            'threshold_std': 0.0,
            'bandwidth_history': [],
            'density_peaks': [],
            'density_valleys': []
        }
    
    def set_percentile(self, percentile: float) -> None:
        """
        Update percentile for threshold computation.
        
        Args:
            percentile: New percentile value (0-100)
        """
        if not 0 <= percentile <= 100:
            raise ValueError(f"Percentile must be between 0 and 100, got {percentile}")
        
        self.percentile = percentile
    
    def set_bandwidth_method(self, method: str) -> None:
        """
        Update bandwidth selection method.
        
        Args:
            method: New bandwidth method ('scott', 'silverman', 'adaptive')
        """
        self.bandwidth_method = method
        self.bandwidth_selector = self._create_bandwidth_selector()
    
    def get_density_function(self, eval_points: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get density function values for visualization.
        
        Args:
            eval_points: Points to evaluate density at (optional)
            
        Returns:
            Tuple of (evaluation_points, density_values)
        """
        if self.kde_model is None:
            raise ValueError("KDE model not fitted")
        
        if eval_points is None:
            if self.fitted_data_range is None:
                raise ValueError("No data range available")
            
            data_min, data_max = self.fitted_data_range
            eval_points = np.linspace(data_min, data_max, 200)
        
        if HAS_SKLEARN:
            log_densities = self.kde_model.score_samples(eval_points.reshape(-1, 1))
            densities = np.exp(log_densities)
        else:
            densities = self.kde_model(eval_points)
        
        return eval_points, densities


class MultiModalKDEThresholder(KDEAdaptiveThresholder):
    """
    Enhanced KDE thresholder for multi-modal distributions.
    
    This variant is designed to handle anomaly score distributions that may
    have multiple modes, which is common in complex anomaly detection scenarios.
    """
    
    def __init__(self, **kwargs):
        """Initialize multi-modal KDE thresholder."""
        super().__init__(**kwargs)
        self.mode_detection_enabled = True
        self.min_mode_separation = 0.1
    
    def _compute_kde_threshold(self) -> float:
        """
        Compute threshold with multi-modal awareness.
        
        Returns:
            Multi-modal aware threshold
        """
        if not self.mode_detection_enabled:
            return super()._compute_kde_threshold()
        
        # Get density function
        eval_points, densities = self.get_density_function()
        
        # Detect modes
        modes = self._detect_modes(eval_points, densities)
        
        if len(modes) <= 1:
            # Single mode, use standard approach
            return super()._compute_kde_threshold()
        
        # Multi-modal distribution, use valley-based threshold
        valleys = self._find_valleys_between_modes(eval_points, densities, modes)
        
        if len(valleys) > 0:
            # Use the valley closest to the target percentile
            target_percentile = self.percentile / 100.0
            
            # Compute CDF
            densities_norm = densities / np.trapz(densities, eval_points)
            cdf = np.cumsum(densities_norm) * (eval_points[1] - eval_points[0])
            
            # Find valley closest to target percentile
            best_valley = None
            best_distance = float('inf')
            
            for valley_point in valleys:
                valley_idx = np.argmin(np.abs(eval_points - valley_point))
                valley_percentile = cdf[valley_idx]
                distance = abs(valley_percentile - target_percentile)
                
                if distance < best_distance:
                    best_distance = distance
                    best_valley = valley_point
            
            return float(best_valley) if best_valley is not None else super()._compute_kde_threshold()
        
        # Fallback to standard method
        return super()._compute_kde_threshold()
    
    def _detect_modes(self, eval_points: np.ndarray, densities: np.ndarray) -> List[float]:
        """
        Detect modes in density function.
        
        Args:
            eval_points: Evaluation points
            densities: Density values
            
        Returns:
            List of mode locations
        """
        modes = []
        
        # Find local maxima
        for i in range(1, len(densities) - 1):
            if densities[i] > densities[i-1] and densities[i] > densities[i+1]:
                # Check if this is a significant mode
                if densities[i] > 0.1 * np.max(densities):  # At least 10% of max density
                    modes.append(eval_points[i])
        
        # Filter modes that are too close together
        filtered_modes = []
        for mode in modes:
            is_separate = True
            for existing_mode in filtered_modes:
                if abs(mode - existing_mode) < self.min_mode_separation:
                    is_separate = False
                    break
            
            if is_separate:
                filtered_modes.append(mode)
        
        return filtered_modes
    
    def _find_valleys_between_modes(self,
                                   eval_points: np.ndarray,
                                   densities: np.ndarray,
                                   modes: List[float]) -> List[float]:
        """
        Find valleys between detected modes.
        
        Args:
            eval_points: Evaluation points
            densities: Density values
            modes: Detected mode locations
            
        Returns:
            List of valley locations
        """
        valleys = []
        
        # Sort modes
        sorted_modes = sorted(modes)
        
        # Find valleys between consecutive modes
        for i in range(len(sorted_modes) - 1):
            mode1 = sorted_modes[i]
            mode2 = sorted_modes[i + 1]
            
            # Find indices for the region between modes
            start_idx = np.argmin(np.abs(eval_points - mode1))
            end_idx = np.argmin(np.abs(eval_points - mode2))
            
            if start_idx < end_idx:
                # Find minimum density in this region
                region_densities = densities[start_idx:end_idx+1]
                min_idx = np.argmin(region_densities)
                valley_point = eval_points[start_idx + min_idx]
                valleys.append(valley_point)
        
        return valleys