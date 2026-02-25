"""
CUDA内存检测和监控工具 - 修正版
安全的GPU内存检测，处理内存已被占用的情况
"""

import torch
import psutil
import gc
import time
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import subprocess
import json
import warnings
import os


class SafeCUDAMemoryTester:
    """安全的CUDA内存测试器"""

    def __init__(self):
        self.device_info = {}
        self.memory_history = []
        self.test_results = {}

        # 设置环境变量以获得更好的错误信息
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    def safe_cuda_operation(self, operation_func, device_id: int = 0, max_retries: int = 3):
        """安全执行CUDA操作"""
        for attempt in range(max_retries):
            try:
                # 清理内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()

                return operation_func(device_id)

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"⚠️  Attempt {attempt + 1}/{max_retries}: CUDA OOM, trying to clear memory...")
                    self.force_cleanup_memory(device_id)
                    time.sleep(1)  # 等待内存释放

                    if attempt == max_retries - 1:
                        print(f"❌ Failed after {max_retries} attempts: {e}")
                        return {'error': f'CUDA OOM after {max_retries} attempts', 'details': str(e)}
                else:
                    raise e
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                return {'error': 'Unexpected error', 'details': str(e)}

    def force_cleanup_memory(self, device_id: int = 0):
        """强制清理GPU内存"""
        try:
            if torch.cuda.is_available():
                # 清理PyTorch缓存
                torch.cuda.empty_cache()

                # 强制垃圾回收
                gc.collect()

                # 尝试重置CUDA上下文（如果可能）
                try:
                    # 这个方法在某些PyTorch版本中可能不可用
                    if hasattr(torch.cuda, 'ipc_collect'):
                        torch.cuda.ipc_collect()
                except:
                    pass

                print(f"🧹 Cleaned up memory for GPU {device_id}")

        except Exception as e:
            print(f"⚠️  Memory cleanup warning: {e}")

    def detect_hardware(self) -> Dict:
        """检测硬件配置 - 安全版本"""
        hardware_info = {
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'pytorch_version': torch.__version__,
            'cpu_count': psutil.cpu_count(),
            'cpu_memory_gb': psutil.virtual_memory().total / (1024**3),
            'gpu_devices': []
        }

        if torch.cuda.is_available():
            try:
                device_count = torch.cuda.device_count()
                for i in range(device_count):
                    try:
                        device_props = torch.cuda.get_device_properties(i)
                        gpu_info = {
                            'device_id': i,
                            'name': device_props.name,
                            'total_memory_gb': device_props.total_memory / (1024**3),
                            'major': device_props.major,
                            'minor': device_props.minor,
                            'multi_processor_count': device_props.multi_processor_count,
                            'status': 'detected'
                        }
                        hardware_info['gpu_devices'].append(gpu_info)

                    except Exception as e:
                        gpu_info = {
                            'device_id': i,
                            'name': 'Unknown',
                            'total_memory_gb': 0,
                            'status': 'error',
                            'error': str(e)
                        }
                        hardware_info['gpu_devices'].append(gpu_info)

            except Exception as e:
                hardware_info['gpu_detection_error'] = str(e)

        self.device_info = hardware_info
        return hardware_info

    def get_nvidia_smi_memory(self) -> Dict:
        """使用nvidia-smi获取内存信息（更可靠）"""
        try:
            # 使用nvidia-smi获取详细信息
            result = subprocess.run([
                'nvidia-smi',
                '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw',
                '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=10)

            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                gpu_info = []

                for line in lines:
                    if line.strip():
                        parts = [part.strip() for part in line.split(',')]
                        if len(parts) >= 7:
                            try:
                                gpu_data = {
                                    'index': int(parts[0]),
                                    'name': parts[1],
                                    'memory_total_mb': int(parts[2]),
                                    'memory_used_mb': int(parts[3]),
                                    'memory_free_mb': int(parts[4]),
                                    'utilization_percent': int(parts[5]) if parts[5] != '[Not Supported]' else 0,
                                    'temperature_c': int(parts[6]) if parts[6] != '[Not Supported]' else 0,
                                    'power_draw_w': float(parts[7]) if len(parts) > 7 and parts[7] != '[Not Supported]' else 0
                                }
                                gpu_info.append(gpu_data)
                            except (ValueError, IndexError) as e:
                                print(f"⚠️  Failed to parse nvidia-smi line: {line}, error: {e}")
                                continue

                return {'success': True, 'gpus': gpu_info}

        except subprocess.TimeoutExpired:
            return {'success': False, 'error': 'nvidia-smi timeout'}
        except FileNotFoundError:
            return {'success': False, 'error': 'nvidia-smi not found'}
        except Exception as e:
            return {'success': False, 'error': str(e)}

        return {'success': False, 'error': 'Unknown error'}

    def get_current_memory_info_safe(self, device_id: int = 0) -> Dict:
        """安全获取当前内存使用情况"""

        def _get_memory_info(device_id):
            # 首先尝试使用nvidia-smi
            nvidia_info = self.get_nvidia_smi_memory()
            if nvidia_info['success']:
                for gpu in nvidia_info['gpus']:
                    if gpu['index'] == device_id:
                        return {
                            'device_id': device_id,
                            'allocated_gb': gpu['memory_used_mb'] / 1024,
                            'total_gb': gpu['memory_total_mb'] / 1024,
                            'free_gb': gpu['memory_free_mb'] / 1024,
                            'utilization_percent': (gpu['memory_used_mb'] / gpu['memory_total_mb']) * 100,
                            'source': 'nvidia-smi',
                            'additional_info': {
                                'gpu_utilization': gpu['utilization_percent'],
                                'temperature': gpu['temperature_c'],
                                'power_draw': gpu['power_draw_w']
                            }
                        }

            # 如果nvidia-smi失败，尝试PyTorch方法
            try:
                # 小心地同步
                torch.cuda.synchronize(device_id)

                allocated = torch.cuda.memory_allocated(device_id) / (1024**3)
                reserved = torch.cuda.memory_reserved(device_id) / (1024**3)
                total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
                free = total - reserved

                return {
                    'device_id': device_id,
                    'allocated_gb': allocated,
                    'reserved_gb': reserved,
                    'total_gb': total,
                    'free_gb': free,
                    'utilization_percent': (reserved / total) * 100,
                    'source': 'pytorch'
                }

            except Exception as e:
                raise e

        result = self.safe_cuda_operation(_get_memory_info, device_id)
        return result

    def memory_stress_test_safe(self, device_id: int = 0, max_test_gb: float = None) -> Dict:
        """安全的内存压力测试"""
        print(f"🧪 Starting safe memory stress test on GPU {device_id}...")

        # 先获取基础信息
        nvidia_info = self.get_nvidia_smi_memory()
        if not nvidia_info['success']:
            return {'error': 'Cannot get GPU memory info', 'details': nvidia_info['error']}

        # 找到目标GPU
        target_gpu = None
        for gpu in nvidia_info['gpus']:
            if gpu['index'] == device_id:
                target_gpu = gpu
                break

        if not target_gpu:
            return {'error': f'GPU {device_id} not found'}

        total_memory_gb = target_gpu['memory_total_mb'] / 1024
        free_memory_gb = target_gpu['memory_free_mb'] / 1024

        if max_test_gb is None:
            max_test_gb = free_memory_gb * 0.8  # 只测试80%的可用内存

        test_results = {
            'device_id': device_id,
            'total_memory_gb': total_memory_gb,
            'initial_free_gb': free_memory_gb,
            'max_test_gb': max_test_gb,
            'allocation_history': [],
            'max_allocated_gb': 0,
            'allocation_successful': True,
            'error_message': None
        }

        if free_memory_gb < 0.5:  # 如果可用内存小于500MB
            test_results['allocation_successful'] = False
            test_results['error_message'] = f'Insufficient free memory: {free_memory_gb:.2f}GB'
            return test_results

        def _stress_test(device_id):
            allocated_tensors = []
            allocation_step = min(0.1, free_memory_gb / 10)  # 动态调整步长
            current_allocation = 0

            try:
                while current_allocation < max_test_gb:
                    # 检查当前可用内存
                    current_nvidia_info = self.get_nvidia_smi_memory()
                    if current_nvidia_info['success']:
                        for gpu in current_nvidia_info['gpus']:
                            if gpu['index'] == device_id:
                                current_free = gpu['memory_free_mb'] / 1024
                                if current_free < allocation_step:
                                    print(f"   ⚠️  Stopping test: only {current_free:.2f}GB free")
                                    return allocated_tensors, current_allocation

                    # 分配tensor
                    size = int(allocation_step * 1024**3 / 4)  # float32 = 4 bytes
                    tensor = torch.randn(size, device=f'cuda:{device_id}')
                    allocated_tensors.append(tensor)

                    current_allocation += allocation_step

                    # 记录历史
                    memory_info = self.get_nvidia_smi_memory()
                    if memory_info['success']:
                        for gpu in memory_info['gpus']:
                            if gpu['index'] == device_id:
                                test_results['allocation_history'].append({
                                    'step': len(allocated_tensors),
                                    'target_gb': current_allocation,
                                    'used_gb': gpu['memory_used_mb'] / 1024,
                                    'free_gb': gpu['memory_free_mb'] / 1024
                                })

                    test_results['max_allocated_gb'] = current_allocation
                    print(f"   Step {len(allocated_tensors)}: Allocated {current_allocation:.2f}GB")

                    # 安全间隔
                    time.sleep(0.1)

                return allocated_tensors, current_allocation

            except RuntimeError as e:
                if "out of memory" in str(e):
                    test_results['allocation_successful'] = False
                    test_results['error_message'] = str(e)
                    print(f"   ❌ OOM at {current_allocation:.2f}GB")
                return allocated_tensors, current_allocation

        # 执行测试
        result = self.safe_cuda_operation(_stress_test, device_id)

        if isinstance(result, dict) and 'error' in result:
            test_results.update(result)
        else:
            allocated_tensors, final_allocation = result
            # 清理
            del allocated_tensors
            self.force_cleanup_memory(device_id)

        return test_results

    def comprehensive_test_safe(self, model_config: Optional[Dict] = None) -> Dict:
        """安全的综合内存测试"""
        print("🚀 Starting safe comprehensive CUDA memory test...")

        results = {
            'timestamp': time.time(),
            'hardware_info': self.detect_hardware(),
            'nvidia_smi': self.get_nvidia_smi_memory(),
            'memory_tests': {},
            'model_estimation': None,
            'recommendations': {}
        }

        if not torch.cuda.is_available():
            results['error'] = 'CUDA not available'
            return results

        # 使用nvidia-smi信息进行测试
        nvidia_info = results['nvidia_smi']
        if not nvidia_info['success']:
            results['error'] = f"Cannot get GPU info: {nvidia_info['error']}"
            return results

        # 对每个GPU进行安全测试
        for gpu_info in nvidia_info['gpus']:
            device_id = gpu_info['index']
            print(f"\n📍 Testing GPU {device_id}: {gpu_info['name']}")

            # 当前内存状态
            current_memory = self.get_current_memory_info_safe(device_id)

            # 只有在有足够可用内存时才进行压力测试
            if isinstance(current_memory, dict) and 'free_gb' in current_memory:
                if current_memory['free_gb'] > 0.5:  # 至少500MB可用
                    stress_test = self.memory_stress_test_safe(device_id)
                else:
                    stress_test = {
                        'skipped': True,
                        'reason': f"Insufficient free memory: {current_memory['free_gb']:.2f}GB"
                    }
            else:
                stress_test = {'skipped': True, 'reason': 'Cannot get memory info'}

            results['memory_tests'][device_id] = {
                'current_memory': current_memory,
                'stress_test': stress_test,
                'gpu_info': gpu_info
            }

            # 生成建议
            if isinstance(current_memory, dict) and 'free_gb' in current_memory:
                available_memory = current_memory['free_gb']
            else:
                available_memory = gpu_info['memory_free_mb'] / 1024

            recommendations = self.generate_config_recommendations(available_memory)
            results['recommendations'][device_id] = recommendations

        # 模型内存估计
        if model_config:
            results['model_estimation'] = self.model_memory_estimation(model_config)

        return results

    def model_memory_estimation(self, model_config: Dict) -> Dict:
        """估计模型内存需求"""
        print("🔍 Estimating model memory requirements...")

        # 参数估计
        hidden_dim = model_config.get('hidden_dim', 128)
        time_encoding_dim = model_config.get('time_encoding_dim', 32)
        num_features = model_config.get('num_features', 61)
        look_window = model_config.get('look_window', 20)
        num_attention_heads = model_config.get('num_attention_heads', 8)
        batch_size = model_config.get('batch_size', 8)

        # 更精确的参数估计
        combined_dim = hidden_dim + time_encoding_dim

        # 各组件参数估计
        node_encoder_params = hidden_dim * num_features * 3  # 编码层
        time_encoder_params = time_encoding_dim * 128  # 时间编码
        attention_params = combined_dim * combined_dim * num_attention_heads * 4  # Q,K,V,O
        ode_params = combined_dim * model_config.get('ode_hidden_dim', 64) * 4  # ODE网络
        decoder_params = combined_dim * num_features * model_config.get('decoder_layers', 2) * 2  # 解码器

        total_params = (node_encoder_params + time_encoder_params +
                       attention_params + ode_params + decoder_params)

        # 内存估计 (bytes)
        param_memory = total_params * 4  # float32
        gradient_memory = total_params * 4  # 梯度
        optimizer_memory = total_params * 8  # Adam状态

        # 激活内存估计
        nodes_per_graph = look_window * num_features
        activation_memory = (batch_size * nodes_per_graph * combined_dim * 8 +  # 主要激活
                           batch_size * look_window * num_features * 4 +  # 输入输出
                           batch_size * nodes_per_graph * nodes_per_graph * 4 / num_attention_heads)  # 注意力矩阵

        total_memory = param_memory + gradient_memory + optimizer_memory + activation_memory

        return {
            'model_params': total_params,
            'breakdown': {
                'node_encoder': node_encoder_params,
                'time_encoder': time_encoder_params,
                'attention': attention_params,
                'ode': ode_params,
                'decoder': decoder_params
            },
            'memory_breakdown_mb': {
                'parameters': param_memory / (1024**2),
                'gradients': gradient_memory / (1024**2),
                'optimizer': optimizer_memory / (1024**2),
                'activations': activation_memory / (1024**2)
            },
            'total_estimated_mb': total_memory / (1024**2),
            'total_estimated_gb': total_memory / (1024**3),
            'safety_factor': 1.5,
            'recommended_memory_gb': total_memory / (1024**3) * 1.5
        }

    def generate_config_recommendations(self, available_memory_gb: float) -> Dict:
        """根据可用内存生成配置建议"""
        recommendations = {
            'available_memory_gb': available_memory_gb,
            'config_tier': '',
            'recommended_config': {},
            'warnings': [],
            'optimizations': []
        }

        if available_memory_gb >= 12:
            recommendations['config_tier'] = 'High-End (RTX 4090 Full)'
            recommendations['recommended_config'] = {
                'look_window': 20,
                'batch_size': 16,
                'hidden_dim': 256,
                'time_encoding_dim': 64,
                'num_attention_heads': 16,
                'target_static_edges': 500,
                'use_multilevel_graph': True,
                'use_causal_edges': True,
                'correlation_threshold': 0.3
            }
        elif available_memory_gb >= 8:
            recommendations['config_tier'] = 'High (RTX 4090 Medium)'
            recommendations['recommended_config'] = {
                'look_window': 15,
                'batch_size': 8,
                'hidden_dim': 128,
                'time_encoding_dim': 32,
                'num_attention_heads': 8,
                'target_static_edges': 200,
                'use_multilevel_graph': True,
                'use_causal_edges': False,
                'correlation_threshold': 0.4
            }
        elif available_memory_gb >= 4:
            recommendations['config_tier'] = 'Medium'
            recommendations['recommended_config'] = {
                'look_window': 10,
                'batch_size': 4,
                'hidden_dim': 64,
                'time_encoding_dim': 16,
                'num_attention_heads': 4,
                'target_static_edges': 100,
                'use_multilevel_graph': False,
                'use_causal_edges': False,
                'correlation_threshold': 0.6
            }
        elif available_memory_gb >= 2:
            recommendations['config_tier'] = 'Low'
            recommendations['recommended_config'] = {
                'look_window': 8,
                'batch_size': 2,
                'hidden_dim': 32,
                'time_encoding_dim': 8,
                'num_attention_heads': 2,
                'target_static_edges': 50,
                'use_multilevel_graph': False,
                'use_causal_edges': False,
                'correlation_threshold': 0.7
            }
        else:
            recommendations['config_tier'] = 'Minimal/CPU'
            recommendations['recommended_config'] = {
                'look_window': 5,
                'batch_size': 1,
                'hidden_dim': 16,
                'time_encoding_dim': 4,
                'num_attention_heads': 1,
                'target_static_edges': 20,
                'use_multilevel_graph': False,
                'use_causal_edges': False,
                'device': 'cpu',
                'correlation_threshold': 0.8
            }
            recommendations['warnings'].append("Very low GPU memory, strongly recommend CPU training")

        # 添加优化建议
        if available_memory_gb < 8:
            recommendations['optimizations'].extend([
                "Use gradient checkpointing",
                "Enable mixed precision training",
                "Reduce sequence length",
                "Use smaller batch size"
            ])

        return recommendations

    def print_test_report(self, results: Dict):
        """打印测试报告"""
        print("\n" + "="*80)
        print("🎯 SAFE CUDA MEMORY TEST REPORT")
        print("="*80)

        # 硬件信息
        hw_info = results['hardware_info']
        print(f"\n💻 Hardware Information:")
        print(f"   CUDA Available: {hw_info['cuda_available']}")
        print(f"   CUDA Version: {hw_info['cuda_version']}")
        print(f"   PyTorch Version: {hw_info['pytorch_version']}")
        print(f"   CPU Cores: {hw_info['cpu_count']}")
        print(f"   System RAM: {hw_info['cpu_memory_gb']:.1f}GB")

        # GPU信息
        if hw_info['gpu_devices']:
            print(f"\n🎮 GPU Information:")
            for gpu in hw_info['gpu_devices']:
                print(f"   GPU {gpu['device_id']}: {gpu['name']}")
                print(f"      Total Memory: {gpu.get('total_memory_gb', 0):.1f}GB")
                if gpu.get('status') == 'error':
                    print(f"      ⚠️  Error: {gpu.get('error', 'Unknown')}")

        # nvidia-smi信息
        nvidia_info = results.get('nvidia_smi', {})
        if nvidia_info.get('success'):
            print(f"\n📊 Current GPU Status (nvidia-smi):")
            for gpu in nvidia_info['gpus']:
                print(f"   GPU {gpu['index']}: {gpu['name']}")
                print(f"      Memory: {gpu['memory_used_mb']:.0f}MB / {gpu['memory_total_mb']:.0f}MB "
                      f"({(gpu['memory_used_mb']/gpu['memory_total_mb']*100):.1f}% used)")
                print(f"      Available: {gpu['memory_free_mb']:.0f}MB ({gpu['memory_free_mb']/1024:.1f}GB)")
                if gpu['utilization_percent'] > 0:
                    print(f"      GPU Utilization: {gpu['utilization_percent']}%")
                if gpu['temperature_c'] > 0:
                    print(f"      Temperature: {gpu['temperature_c']}°C")

        # 内存测试结果
        if 'memory_tests' in results:
            print(f"\n🧪 Memory Test Results:")
            for device_id, test_data in results['memory_tests'].items():
                print(f"\n   GPU {device_id}:")

                current = test_data['current_memory']
                if isinstance(current, dict) and 'error' not in current:
                    print(f"      Current Usage: {current.get('allocated_gb', 0):.2f}GB")
                    print(f"      Available: {current.get('free_gb', 0):.2f}GB")
                    print(f"      Source: {current.get('source', 'unknown')}")
                else:
                    print(f"      ⚠️  Memory info error: {current.get('error', 'Unknown')}")

                stress = test_data['stress_test']
                if stress.get('skipped'):
                    print(f"      Stress Test: Skipped ({stress['reason']})")
                elif stress.get('allocation_successful', False):
                    print(f"      Max Tested: {stress['max_allocated_gb']:.2f}GB")
                    print(f"      Stress Test: ✅ Passed")
                else:
                    print(f"      Stress Test: ❌ Failed")
                    if stress.get('error_message'):
                        print(f"      Error: {stress['error_message']}")

        # 配置建议
        if 'recommendations' in results:
            print(f"\n💡 Configuration Recommendations:")
            for device_id, rec in results['recommendations'].items():
                print(f"\n   GPU {device_id} - {rec['config_tier']} ({rec['available_memory_gb']:.1f}GB available):")
                config = rec['recommended_config']

                print(f"      📋 Recommended Settings:")
                for key, value in config.items():
                    print(f"         {key}: {value}")

                if rec['warnings']:
                    print(f"      ⚠️  Warnings:")
                    for warning in rec['warnings']:
                        print(f"         - {warning}")

                if rec['optimizations']:
                    print(f"      🔧 Optimization Tips:")
                    for opt in rec['optimizations']:
                        print(f"         - {opt}")

        # 模型估计
        if results.get('model_estimation'):
            est = results['model_estimation']
            print(f"\n🔍 Model Memory Estimation:")
            print(f"   Parameters: {est['model_params']:,}")
            print(f"   Memory Breakdown:")
            for component, memory in est['memory_breakdown_mb'].items():
                print(f"      {component.capitalize()}: {memory:.1f}MB")
            print(f"   Total Required: {est['total_estimated_gb']:.2f}GB")
            print(f"   Recommended (with safety): {est['recommended_memory_gb']:.2f}GB")


def quick_memory_test_safe():
    """安全的快速内存测试"""
    tester = SafeCUDAMemoryTester()

    # 简化配置用于测试
    test_config = {
        'num_features': 61,
        'look_window': 15,
        'hidden_dim': 128,
        'time_encoding_dim': 32,
        'num_attention_heads': 8,
        'batch_size': 8
    }

    print("🔧 Starting safe CUDA memory test...")
    print("This test will safely handle out-of-memory situations.")

    results = tester.comprehensive_test_safe(test_config)
    tester.print_test_report(results)

    return results


def main():
    """主函数"""
    print("🔧 Safe CUDA Memory Tester")
    print("This version safely handles GPU memory issues.")

    try:
        results = quick_memory_test_safe()

        # 保存结果到文件
        import json
        with open('cuda_memory_test_results.json', 'w') as f:
            # 转换不可序列化的对象
            serializable_results = {}
            for key, value in results.items():
                try:
                    json.dumps(value)  # 测试是否可序列化
                    serializable_results[key] = value
                except:
                    serializable_results[key] = str(value)

            json.dump(serializable_results, f, indent=2)

        print("\n💾 Results saved to 'cuda_memory_test_results.json'")

        # 返回推荐配置
        if 'recommendations' in results:
            print("\n🎯 Quick Configuration Suggestions:")
            for device_id, rec in results['recommendations'].items():
                print(f"\nFor GPU {device_id} ({rec['available_memory_gb']:.1f}GB available):")
                print("Use this config in your training script:")
                print("```python")
                config = rec['recommended_config']
                for key, value in config.items():
                    if isinstance(value, str):
                        print(f"'{key}': '{value}',")
                    else:
                        print(f"'{key}': {value},")
                print("```")

    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()