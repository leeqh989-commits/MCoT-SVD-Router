"""
MCoT-SVD Router 测试套件

所有测试在模拟模式 (SIMULATION_MODE=True) 下运行，不调用真实 API。
"""
import os
import sys

# 确保项目根目录在 sys.path 中，使 code 包可导入
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
