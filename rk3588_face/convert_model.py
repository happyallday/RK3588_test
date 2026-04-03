#!/usr/bin/env python3
"""
模型转换脚本 - 将ONNX模型转换为RKNN格式
需要在x86 Linux上安装 rknn-toolkit2 运行
"""

import os
import sys
import numpy as np

try:
    from rknn.api import RKNN
except ImportError:
    print("ERROR: rknn-toolkit2 未安装")
    print("安装: pip install rknn-toolkit2")
    sys.exit(1)


def convert_retinaface(onnx_path: str, output_path: str, target_platform: str = "rk3588"):
    print(f"[INFO] 转换 RetinaFace: {onnx_path} -> {output_path}")
    
    rknn = RKNN()
    
    print("[1/4] 加载ONNX模型...")
    rknn.load_onnx(onnx_path)
    
    print("[2/4] 构建RKNN模型...")
    rknn.build(
        inputs=['input'],
        input_size_list=[[640, 640, 3]],
        do_quantization=True,
        dataset='./dataset.txt',
        mean_values=[[0.485, 0.406, 0.456]],
        std_values=[[0.229, 0.224, 0.225]]
    )
    
    print("[3/4] 导出RKNN模型...")
    rknn.export_rknn(output_path)
    
    print("[4/4] 完成!")
    rknn.release()
    
    return True


def convert_arcface(onnx_path: str, output_path: str, target_platform: str = "rk3588"):
    print(f"[INFO] 转换 ArcFace: {onnx_path} -> {output_path}")
    
    rknn = RKNN()
    
    print("[1/4] 加载ONNX模型...")
    rknn.load_onnx(onnx_path)
    
    print("[2/4] 构建RKNN模型...")
    rknn.build(
        inputs=['input'],
        input_size_list=[[112, 112, 3]],
        do_quantization=True,
        dataset='./dataset.txt',
        mean_values=[[0.5, 0.5, 0.5]],
        std_values=[[0.5, 0.5, 0.5]]
    )
    
    print("[3/4] 导出RKNN模型...")
    rknn.export_rknn(output_path)
    
    print("[4/4] 完成!")
    rknn.release()
    
    return True


def create_dataset_file(num_samples: int = 100):
    """创建空数据集文件用于量化"""
    with open('./dataset.txt', 'w') as f:
        f.write('')
    print("[INFO] 创建数据集文件: dataset.txt")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='ONNX to RKNN 模型转换')
    parser.add_argument('--model', choices=['retinaface', 'arcface'], required=True)
    parser.add_argument('--input', required=True, help='输入ONNX模型路径')
    parser.add_argument('--output', required=True, help='输出RKNN模型路径')
    parser.add_argument('--platform', default='rk3588', help='目标平台')
    
    args = parser.parse_args()
    
    create_dataset_file()
    
    if args.model == 'retinaface':
        convert_retinaface(args.input, args.output, args.platform)
    else:
        convert_arcface(args.input, args.output, args.platform)


if __name__ == '__main__':
    main()