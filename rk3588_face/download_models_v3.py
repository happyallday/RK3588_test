#!/usr/bin/env python3
"""
RK3588 人脸检测识别模型下载脚本
"""

import os
import sys

def main():
    print("""
========================================
  RK3588 人脸模型下载工具
========================================

模型获取方式:

## 方案1: 使用 InspireFace (推荐，最简单)

InspireFace 是一个专门为 Rockchip 设备优化的开源人脸识别库，
同时支持人脸检测、关键点检测、人脸识别。

### 安装 (RK3588设备上):
# 安装Python包
pip install inspireface

# 安装依赖
pip install opencv-python loguru tqdm

### 使用示例:
import cv2
import inspireface as isf

session = isf.InspireFaceSession(
    opt=isf.HF_ENABLE_NONE,
    detect_mode=isf.HF_DETECT_MODE_ALWAYS_DETECT
)

image = cv2.imread("test.jpg")
faces = session.face_detection(image)
print(f"检测到 {len(faces)} 个人脸")

# 人脸特征提取
feature = session.face_feature_extraction(image, faces[0])


## 方案2: 从 rknn_model_zoo 获取 (需要转换)

# 克隆仓库
git clone https://github.com/airockchip/rknn_model_zoo.git
cd rknn_model_zoo/examples/RetinaFace

# 下载模型
cd model && ./download_model.sh

# 转换为RKNN (需要 x86 Linux + rknn-toolkit2)
cd ../python
python convert.py ../model/RetinaFace_mobile320.onnx rk3588

# 输出: ../model/RetinaFace_mobile320.rknn

# 人脸识别模型: 参考 rknn_model_zoo 中的 face_recognition 示例


## 方案3: 直接下载预编译 RKNN 模型

# RetinaFace RKNN:
# https://github.com/airockchip/rknn_model_zoo/releases
# 查找 RetinaFace 预编译模型

# ArcFace RKNN:
# https://huggingface.co/AuraFace/arcface-rknn


## 快速开始 (InspireFace)

# 1. 在 RK3588 上安装:
pip install inspireface opencv-python

# 2. 测试:
python3 -c "import inspireface; print('InspireFace OK')"

# 3. 运行示例
参考: https://doc.inspireface.online/
========================================
""")

if __name__ == "__main__":
    main()