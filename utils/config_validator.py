"""
Configuration Validator for THeGraL-AD Model.

This module provides comprehensive validation utilities for model configurations,
including parameter range checking, dependency validation, and compatibility testing.
"""

from typing import Dict, List, Tuple, Any, Optional, Union
import warnings
from pathlib import Path
import torch

from models.core.data_structures import ModelConfig, THEGData


class ConfigurationValidator:
    """
    Comprehensive configuration validator for THeGraL-AD model.
    
    This validator provides:
    1. Parameter range and type validation
    2. Inter-parameter dependency checking
    3. Hardware compatibility validation
    4. Performance estimation and warnings
    5. Configuration optimization suggestions
    """
    
    def __init__(self):
        """Initialize the configuration validator."""
        self.validation_results = {}
        self.warnings_list = []
        self.errors_list = []
        
    def validate_config(self, config: ModelConfig, 
                       data_info: Optional[Dict] = None,
                       hardware_info: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Perform comprehensive configuration validation.
        
        Args:
            config: ModelConfig to validate
            data_info: Optional data information (batch_size, seq_length, num_nodes, etc.)
            hardware_info: Optional hardware information (GPU memory, CPU cores, etc.)
            
        Returns:
            Dictionary with validation results
        """
        self.validation_results = {}
        self.warnings_list = []
        self.errors_list = []
        
        # Core parameter validation
        self._validate_core_parameters(config)
        
        # Component-specific validation
        self._validate_theg_parameters(config)
        self._validate_ncde_parameters(config)
        self._validate_attention_parameters(config)
        self._validate_decoder_parameters(config)
        self._validate_anomaly_parameters(config)
        self._validate_kde_parameters(config)
        
        # Inter-parameter dependency validation
        self._validate_parameter_dependencies(config)
        
        # Performance and memory estimation
        if data_info:
            self._estimate_performance_requirements(config, data_info)
            
        # Hardware compatibility
        if hardware_info:
            self._validate_hardware_compatibility(config, hardware_info)
            
        # Generate optimization suggestions
        suggestions = self._generate_optimization_suggestions(config, data_info, hardware_info)
        
        return {
            'is_valid': len(self.errors_list) == 0,
            'errors': self.errors_list,
            'warnings': self.warnings_list,
            'validation_results': self.validation_results,
            'optimization_suggestions': suggestions
        }
        
    def _validate_core_parameters(self, config: ModelConfig):
        """Validate core architecture parameters."""
        # Dimension compatibility
        if config.hidden_dim % config.num_heads != 0:
            self.errors_list.append(
                f"hidden_dim ({config.hidden_dim}) must be divisible by num_heads ({config.num_heads})"
            )
            
        # Reasonable dimension ranges
        if config.hidden_dim < 32:
            self.warnings_list.append("hidden_dim < 32 may be too small for complex patterns")
        elif config.hidden_dim > 1024:
            self.warnings_list.append("hidden_dim > 1024 may cause memory issues")
            
        if config.num_heads > config.hidden_dim // 4:
            self.warnings_list.append("Too many attention heads relative to hidden_dim")
            
        self.validation_results['core_parameters'] = 'valid'
        
    def _validate_theg_parameters(self, config: ModelConfig):
        """Validate THEG constructor parameters."""
        # Temporal decay validation
        if config.temporal_decay < 0.5:
            self.warnings_list.append("temporal_decay < 0.5 may cause rapid information loss")
        elif config.temporal_decay > 0.99:
            self.warnings_list.append("temporal_decay > 0.99 may cause gradient issues")
            
        # Gate threshold validation
        if config.gate_threshold < 0.1:
            self.warnings_list.append("gate_threshold < 0.1 may filter too aggressively")
        elif config.gate_threshold > 0.9:
            self.warnings_list.append("gate_threshold > 0.9 may not filter enough")
            
        # Temporal distance validation
        if config.max_temporal_distance > 10:
            self.warnings_list.append("max_temporal_distance > 10 may cause memory issues")
            
        # Edge attribute dimension compatibility
        if config.edge_attr_dim > config.hidden_dim:
            self.warnings_list.append("edge_attr_dim > hidden_dim may be inefficient")
            
        self.validation_results['theg_parameters'] = 'valid'
        
    def _validate_ncde_parameters(self, config: ModelConfig):
        """Validate NCDE processor parameters."""
        # Solver-specific validation
        if config.solver in ['dopri5', 'dopri8'] and (config.rtol > 1e-2 or config.atol > 1e-2):
            self.warnings_list.append("High tolerance values may reduce NCDE accuracy")
            
        # ODE hidden dimension
        if config.ode_hidden_dim < config.hidden_dim // 2:
            self.warnings_list.append("ode_hidden_dim may be too small for complex dynamics")
        elif config.ode_hidden_dim > config.hidden_dim * 4:
            self.warnings_list.append("ode_hidden_dim may be unnecessarily large")
            
        # Gradient clipping
        if config.gradient_clip_value < 0.1:
            self.warnings_list.append("gradient_clip_value < 0.1 may be too aggressive")
        elif config.gradient_clip_value > 10.0:
            self.warnings_list.append("gradient_clip_value > 10.0 may not prevent instability")
            
        # Stability threshold
        if config.stability_threshold < 1e3:
            self.warnings_list.append("stability_threshold may be too low")
        elif config.stability_threshold > 1e8:
            self.warnings_list.append("stability_threshold may be too high")
            
        self.validation_results['ncde_parameters'] = 'valid'
        
    def _validate_attention_parameters(self, config: ModelConfig):
        """Validate attention mechanism parameters."""
        # Dropout validation
        if config.attention_dropout > 0.5:
            self.warnings_list.append("attention_dropout > 0.5 may be too high")
            
        # Fusion strategy compatibility
        if config.attention_fusion_strategy == 'attention' and config.num_heads < 4:
            self.warnings_list.append("attention fusion may need more heads for effectiveness")
            
        self.validation_results['attention_parameters'] = 'valid'
        
    def _validate_decoder_parameters(self, config: ModelConfig):
        """Validate decoder parameters."""
        # Layer count validation
        if config.reconstruction_layers < 2:
            self.warnings_list.append("reconstruction_layers < 2 may be insufficient")
        elif config.reconstruction_layers > 6:
            self.warnings_list.append("reconstruction_layers > 6 may cause overfitting")
            
        if config.prediction_layers < 2:
            self.warnings_list.append("prediction_layers < 2 may be insufficient")
        elif config.prediction_layers > 6:
            self.warnings_list.append("prediction_layers > 6 may cause overfitting")
            
        # Dropout validation
        if config.reconstruction_dropout > 0.5:
            self.warnings_list.append("reconstruction_dropout > 0.5 may be too high")
        if config.prediction_dropout > 0.5:
            self.warnings_list.append("prediction_dropout > 0.5 may be too high")
            
        # Scale validation
        if len(config.reconstruction_scales) > 5:
            self.warnings_list.append("Too many reconstruction scales may increase complexity")
            
        self.validation_results['decoder_parameters'] = 'valid'
        
    def _validate_anomaly_parameters(self, config: ModelConfig):
        """Validate anomaly scoring parameters."""
        # Weight validation
        total_weight = config.reconstruction_weight + config.prediction_weight
        if total_weight < 0.8 or total_weight > 1.2:
            self.warnings_list.append(
                f"Sum of reconstruction and prediction weights ({total_weight:.2f}) should be close to 1.0"
            )
            
        # Temporal consistency weight
        if config.temporal_consistency_weight > 0.5:
            self.warnings_list.append("temporal_consistency_weight > 0.5 may dominate other losses")
            
        # Window size validation
        if config.temporal_window_size > 10:
            self.warnings_list.append("temporal_window_size > 10 may cause memory issues")
            
        # Scale factors validation
        if len(config.anomaly_scale_factors) > 6:
            self.warnings_list.append("Too many anomaly scale factors may increase complexity")
            
        self.validation_results['anomaly_parameters'] = 'valid'
        
    def _validate_kde_parameters(self, config: ModelConfig):
        """Validate KDE thresholder parameters."""
        # Percentile validation
        if config.anomaly_percentile < 90.0:
            self.warnings_list.append("anomaly_percentile < 90% may have high false positive rate")
        elif config.anomaly_percentile > 99.5:
            self.warnings_list.append("anomaly_percentile > 99.5% may miss subtle anomalies")
            
        # Update rate validation
        if config.threshold_update_rate > 0.5:
            self.warnings_list.append("threshold_update_rate > 0.5 may cause instability")
            
        # Minimum samples validation
        if config.min_samples_kde < 30:
            self.warnings_list.append("min_samples_kde < 30 may give unreliable KDE estimates")
        elif config.min_samples_kde > 1000:
            self.warnings_list.append("min_samples_kde > 1000 may slow down threshold computation")
            
        self.validation_results['kde_parameters'] = 'valid'
        
    def _validate_parameter_dependencies(self, config: ModelConfig):
        """Validate inter-parameter dependencies."""
        # Checkpointing dependencies
        if config.enable_checkpointing and config.checkpoint_segments > config.num_layers:
            self.warnings_list.append("checkpoint_segments > num_layers may be inefficient")
            
        # Mixed precision dependencies
        if config.enable_mixed_precision and config.dtype != 'float16':
            self.warnings_list.append("Mixed precision requires dtype='float16' for optimal performance")
            
        # Batch size dependencies
        if config.gradient_accumulation_steps > 1 and config.max_batch_size > 32:
            self.warnings_list.append("Large batch_size with gradient accumulation may cause memory issues")
            
        # Adaptive weighting dependencies
        if config.adaptive_anomaly_weighting and config.weight_adaptation_rate > 0.1:
            self.warnings_list.append("High weight_adaptation_rate may cause training instability")
            
        self.validation_results['parameter_dependencies'] = 'valid'
        
    def _estimate_performance_requirements(self, config: ModelConfig, data_info: Dict):
        """Estimate performance requirements based on configuration and data."""
        batch_size = data_info.get('batch_size', config.batch_size)
        seq_length = data_info.get('seq_length', 100)
        num_nodes = data_info.get('num_nodes', 50)
        
        # Estimate memory requirements (rough approximation)
        # Model parameters
        model_params = (
            config.hidden_dim * config.input_dim +  # Input projection
            config.hidden_dim * config.hidden_dim * config.num_layers * 4 +  # Attention layers
            config.hidden_dim * config.ode_hidden_dim * 2 +  # NCDE
            config.hidden_dim * config.input_dim * 2  # Decoders
        )
        
        # Activation memory
        activation_memory = (
            batch_size * seq_length * num_nodes * config.hidden_dim * 4 *  # Main activations
            (2 if config.enable_checkpointing else config.num_layers)  # Checkpointing factor
        )
        
        # Convert to MB
        model_memory_mb = model_params * 4 / (1024 * 1024)  # 4 bytes per float32
        activation_memory_mb = activation_memory * 4 / (1024 * 1024)
        total_memory_mb = model_memory_mb + activation_memory_mb
        
        self.validation_results['memory_estimate'] = {
            'model_parameters': model_params,
            'model_memory_mb': model_memory_mb,
            'activation_memory_mb': activation_memory_mb,
            'total_memory_mb': total_memory_mb
        }
        
        # Memory warnings
        if total_memory_mb > 8000:  # 8GB
            self.warnings_list.append(f"Estimated memory usage ({total_memory_mb:.0f}MB) may exceed typical GPU memory")
        elif total_memory_mb > 16000:  # 16GB
            self.errors_list.append(f"Estimated memory usage ({total_memory_mb:.0f}MB) likely exceeds available memory")
            
    def _validate_hardware_compatibility(self, config: ModelConfig, hardware_info: Dict):
        """Validate hardware compatibility."""
        gpu_memory_gb = hardware_info.get('gpu_memory_gb', 0)
        cpu_cores = hardware_info.get('cpu_cores', 1)
        has_cuda = hardware_info.get('has_cuda', False)
        
        # GPU memory validation
        estimated_memory_gb = self.validation_results.get('memory_estimate', {}).get('total_memory_mb', 0) / 1024
        
        if config.device == 'cuda' and not has_cuda:
            self.errors_list.append("CUDA device specified but CUDA not available")
        elif config.device == 'cuda' and gpu_memory_gb > 0 and estimated_memory_gb > gpu_memory_gb * 0.8:
            self.warnings_list.append(f"Estimated memory ({estimated_memory_gb:.1f}GB) may exceed GPU memory ({gpu_memory_gb}GB)")
            
        # CPU validation
        if config.device == 'cpu' and cpu_cores < 4:
            self.warnings_list.append("CPU training with < 4 cores may be very slow")
            
        self.validation_results['hardware_compatibility'] = 'checked'
        
    def _generate_optimization_suggestions(self, config: ModelConfig, 
                                         data_info: Optional[Dict] = None,
                                         hardware_info: Optional[Dict] = None) -> List[str]:
        """Generate optimization suggestions based on configuration and constraints."""
        suggestions = []
        
        # Memory optimization suggestions
        estimated_memory = self.validation_results.get('memory_estimate', {}).get('total_memory_mb', 0)
        if estimated_memory > 8000:
            suggestions.append("Consider reducing hidden_dim or enabling gradient checkpointing to reduce memory usage")
            suggestions.append("Use memory_efficient_attention=True for large sequences")
            suggestions.append("Consider using mixed precision training (enable_mixed_precision=True)")
            
        # Performance optimization suggestions
        if config.num_heads > 16:
            suggestions.append("Consider reducing num_heads for better performance")
            
        if config.checkpoint_segments < 4 and estimated_memory > 4000:
            suggestions.append("Increase checkpoint_segments to reduce memory usage")
            
        # Training optimization suggestions
        if config.learning_rate > 1e-2:
            suggestions.append("Consider reducing learning_rate for more stable training")
            
        if config.batch_size > 64 and estimated_memory > 6000:
            suggestions.append("Consider reducing batch_size or using gradient accumulation")
            
        # Component-specific suggestions
        if config.solver == 'dopri5' and data_info and data_info.get('seq_length', 0) > 200:
            suggestions.append("Consider using 'euler' solver for long sequences to improve speed")
            
        if not config.adaptive_anomaly_weighting:
            suggestions.append("Enable adaptive_anomaly_weighting for better anomaly detection performance")
            
        return suggestions
        
    def validate_config_file(self, config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate a configuration file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Validation results
        """
        try:
            config = ModelConfig.load_from_file(config_path)
            return self.validate_config(config)
        except Exception as e:
            return {
                'is_valid': False,
                'errors': [f"Failed to load configuration file: {str(e)}"],
                'warnings': [],
                'validation_results': {},
                'optimization_suggestions': []
            }
            
    def validate_config_compatibility(self, config: ModelConfig, data: THEGData) -> Dict[str, Any]:
        """
        Validate configuration compatibility with actual data.
        
        Args:
            config: ModelConfig to validate
            data: THEGData to check compatibility with
            
        Returns:
            Compatibility validation results
        """
        compatibility_errors = []
        compatibility_warnings = []
        
        # Check input dimension compatibility
        if config.input_dim != data.num_features:
            compatibility_errors.append(
                f"Config input_dim ({config.input_dim}) != data num_features ({data.num_features})"
            )
            
        # Check batch size compatibility
        if config.batch_size > data.batch_size:
            compatibility_warnings.append(
                f"Config batch_size ({config.batch_size}) > data batch_size ({data.batch_size})"
            )
            
        # Check temporal dimension compatibility
        if config.max_temporal_distance > data.num_time_steps:
            compatibility_warnings.append(
                f"Config max_temporal_distance ({config.max_temporal_distance}) > data time steps ({data.num_time_steps})"
            )
            
        return {
            'is_compatible': len(compatibility_errors) == 0,
            'compatibility_errors': compatibility_errors,
            'compatibility_warnings': compatibility_warnings
        }


def create_config_from_data(data_info: Dict[str, Any], 
                           performance_target: str = 'balanced') -> ModelConfig:
    """
    Create an optimized configuration based on data characteristics.
    
    Args:
        data_info: Dictionary with data information (input_dim, num_nodes, seq_length, etc.)
        performance_target: Target performance ('speed', 'accuracy', 'memory', 'balanced')
        
    Returns:
        Optimized ModelConfig
    """
    input_dim = data_info['input_dim']
    num_nodes = data_info.get('num_nodes', 50)
    seq_length = data_info.get('seq_length', 100)
    
    if performance_target == 'speed':
        # Optimize for speed
        hidden_dim = min(128, input_dim * 4)
        config = ModelConfig.create_memory_efficient_config(input_dim, hidden_dim)
        config.solver = 'euler'  # Faster solver
        config.num_heads = 4
        config.enable_multiscale_anomaly = False
        
    elif performance_target == 'accuracy':
        # Optimize for accuracy
        hidden_dim = max(256, input_dim * 8)
        config = ModelConfig.create_high_performance_config(input_dim, hidden_dim)
        config.solver = 'dopri5'  # More accurate solver
        config.num_heads = 16
        config.enable_multiscale_anomaly = True
        
    elif performance_target == 'memory':
        # Optimize for memory efficiency
        hidden_dim = min(64, input_dim * 2)
        config = ModelConfig.create_memory_efficient_config(input_dim, hidden_dim)
        
    else:  # balanced
        # Balanced configuration
        hidden_dim = min(128, max(64, input_dim * 4))
        config = ModelConfig.create_default_config(input_dim, hidden_dim)
        
    # Adjust based on data characteristics
    if seq_length > 200:
        config.enable_checkpointing = True
        config.checkpoint_segments = max(4, seq_length // 50)
        
    if num_nodes > 100:
        config.memory_efficient_attention = True
        config.max_batch_size = min(config.max_batch_size, 32)
        
    return config


def validate_and_suggest_config(config: ModelConfig, 
                               data_info: Optional[Dict] = None,
                               hardware_info: Optional[Dict] = None) -> Tuple[ModelConfig, Dict]:
    """
    Validate configuration and return optimized version with suggestions.
    
    Args:
        config: Original configuration
        data_info: Optional data information
        hardware_info: Optional hardware information
        
    Returns:
        Tuple of (optimized_config, validation_results)
    """
    validator = ConfigurationValidator()
    results = validator.validate_config(config, data_info, hardware_info)
    
    # Create optimized config based on suggestions
    optimized_config = config
    
    # Apply automatic optimizations for critical issues
    if results['validation_results'].get('memory_estimate', {}).get('total_memory_mb', 0) > 8000:
        # Reduce memory usage
        optimized_config.hidden_dim = max(64, optimized_config.hidden_dim // 2)
        optimized_config.enable_checkpointing = True
        optimized_config.checkpoint_segments = max(4, optimized_config.checkpoint_segments)
        
    return optimized_config, results