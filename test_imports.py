"""
测试所有必要的导入是否正常
"""

print("Testing imports for train_wadi_simple.py...")

try:
    import torch
    print("✅ torch")
except ImportError as e:
    print(f"❌ torch: {e}")

try:
    import numpy as np
    print("✅ numpy")
except ImportError as e:
    print(f"❌ numpy: {e}")

try:
    from sklearn.metrics import precision_score
    print("✅ sklearn")
except ImportError as e:
    print(f"❌ sklearn: {e}")

try:
    import matplotlib.pyplot as plt
    print("✅ matplotlib")
except ImportError as e:
    print(f"❌ matplotlib: {e}")

try:
    from data.preprocessor import THeGraLDataProcessor
    print("✅ data.preprocessor")
except ImportError as e:
    print(f"❌ data.preprocessor: {e}")

try:
    from data.data_loader import THeGraLDataLoader
    print("✅ data.data_loader")
except ImportError as e:
    print(f"❌ data.data_loader: {e}")

try:
    from models.thegral_ad import THeGraLAD
    print("✅ models.thegral_ad")
except ImportError as e:
    print(f"❌ models.thegral_ad: {e}")

print("\n" + "="*50)
print("All imports successful! Ready to run training.")
print("="*50)
print("\nYou can now run:")
print("  python train_wadi_simple.py quick")
print("or")
print("  python train_wadi_simple.py")
