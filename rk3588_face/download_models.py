#!/usr/bin/env python3
"""
RK3588 Face Detection & Recognition
Model Download & Conversion Guide

This script provides instructions for obtaining the required models.
"""

RK3588_MODEL_DOWNLOAD = """
===========================================
RK3588 人脸检测识别模型获取指南
===========================================

## 方法1: 从 Rockchip 官方 rknn_model_zoo 下载 (推荐)

### 1.1 RetinaFace 模型
# 官方仓库: https://github.com/airockchip/rknn_model_zoo
# 路径: rknn_model_zoo/examples/retinaface/

# 下载预编译的RKNN模型:
# https://github.com/airockchip/rknn_model_zoo/releases
# 查找 retinaface_rk3588.rknn

### 1.2 ArcFace/人脸识别模型
# 可以从以下来源获取:
# - InsightFace 官方模型转换
# - AuraFace-RKNN: https://huggingface.co/AuraFace/arcface-rknn
# - rknn_model_zoo 中的相关模型


## 方法2: 自己转换模型 (高级)

### 2.1 安装转换工具
pip install rknn-toolkit2

### 2.2 下载ONNX模型
# RetinaFace:
wget https://github.com/onnx/models/raw/main/vision/body_analysis/retinaface/retinaface_mobilenet_v1.onnx

# ArcFace:
wget https://github.com/onnx/models/raw/main/vision/body_analysis/arcface/arcface_r100.onnx

### 2.3 转换为RKNN格式 (在x86机器上运行)
python3 << 'EOF'
from rknn.api import RKNN

# 转换 RetinaFace
retina_model = RKNN()
retina_model.load_onnx('./retinaface_mobilenet_v1.onnx')
retina_model.build(do_quantization=True, dataset='./dataset.txt')
retina_model.export_rknn('./retinaface.rknn')

# 转换 ArcFace
arcface_model = RKNN()
arcface_model.load_onnx('./arcface_r100.onnx')
arcface_model.build(do_quantization=True, dataset='./dataset.txt')
arcface_model.export_rknn('./arcface.rknn')
EOF

### 2.4 复制模型到RK3588设备
scp retinaface.rknn user@rk3588:/path/to/models/
scp arcface.rknn user@rk3588:/path/to/models/


## 方法3: 使用预编译模型 (最快)

### 3.1 从 HuggingFace 下载
# ArcFace RKNN 模型
# https://huggingface.co/AuraFace/arcface-rknn


## NPU 运行时库安装 (RK3588设备上)

# 方法1: 使用Rockchip官方SDK
apt-get install rknn-runtime-lite2

# 方法2: 从源码编译
# 参考: https://github.com/airockchip/rknn_toolkit2
"""


MODEL_CONVERSION_SCRIPT = """
#!/usr/bin/env python3
import os
import sys

def convert_retinaface():
    \"\"\"Convert RetinaFace ONNX to RKNN\"\"\"
    try:
        from rknn.api import RKNN
        
        model = RKNN()
        model.load_onnx('./models/retinaface_mobilenet_v1.onnx')
        model.build(
            inputs=['input'],
            input_size_list=[[640, 640, 3]],
            do_quantization=True,
            dataset='./dataset.txt',
            mean_values=[[0.485, 0.406, 0.456]],
            std_values=[[0.229, 0.224, 0.225]]
        )
        model.export_rknn('./models/retinaface.rknn')
        print("RetinaFace conversion completed!")
        
    except ImportError:
        print("ERROR: rknn-toolkit2 not installed")
        print("Install with: pip install rknn-toolkit2")


def convert_arcface():
    \"\"\"Convert ArcFace ONNX to RKNN\"\"\"
    try:
        from rknn.api import RKNN
        
        model = RKNN()
        model.load_onnx('./models/arcface_r100.onnx')
        model.build(
            inputs=['input'],
            input_size_list=[[112, 112, 3]],
            do_quantization=True,
            dataset='./dataset.txt',
            mean_values=[[0.5, 0.5, 0.5]],
            std_values=[[0.5, 0.5, 0.5]]
        )
        model.export_rknn('./models/arcface.rknn')
        print("ArcFace conversion completed!")
        
    except ImportError:
        print("ERROR: rknn-toolkit2 not installed")


if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('datasets', exist_ok=True)
    
    print("Model conversion tools ready")
    print("Please download ONNX models first")
"""


def main():
    print(RK3588_MODEL_DOWNLOAD)
    
    save_path = "model_conversion_script.py"
    with open(save_path, 'w') as f:
        f.write(MODEL_CONVERSION_SCRIPT)
    print(f"\nConversion script saved to: {save_path}")


if __name__ == '__main__':
    main()