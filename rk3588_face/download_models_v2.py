#!/usr/bin/env python3
"""
RK3588 人脸检测识别模型下载脚本
自动下载 RetinaFace 和 ArcFace 模型
"""

import os
import sys
import urllib.request
import zipfile
import shutil

MODEL_LINKS = {
    "RetinaFace_mobile320": {
        "url": "https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/RetinaFace/RetinaFace_mobile320.onnx",
        "size": "~5MB"
    },
    "RetinaFace_resnet50": {
        "url": "https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/RetinaFace/RetinaFace_resnet50_320.onnx",
        "size": "~15MB"
    }
}

RKNN_ZOO_URL = "https://github.com/airockchip/rknn_model_zoo/archive/refs/heads/main.zip"

def download_file(url: str, dest_path: str) -> bool:
    print(f"Downloading: {url}")
    print(f"Save to: {dest_path}")
    
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"✓ Downloaded: {dest_path}")
        return True
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return False

def download_rknn_model_zoo(dest_dir: str = "rknn_model_zoo_temp") -> bool:
    print("\n=== 下载 rknn_model_zoo (包含转换脚本) ===")
    zip_path = f"{dest_dir}.zip"
    
    if download_file(RKNN_ZOO_URL, zip_path):
        print(f"Extracting to {dest_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('.')
        os.remove(zip_path)
        print("✓ rknn_model_zoo extracted")
        return True
    return False

def download_retinaface_onnx(model_dir: str = "models/onnx") -> bool:
    print("\n=== 下载 RetinaFace ONNX 模型 ===")
    os.makedirs(model_dir, exist_ok=True)
    
    model_name = "RetinaFace_mobile320"
    url = MODEL_LINKS[model_name]["url"]
    dest = os.path.join(model_name, f"{model_name}.onnx")
    
    return download_file(url, dest)

def download_arcface_from_huggingface(model_dir: str = "models/onnx") -> bool:
    print("\n=== 下载 ArcFace 模型 ===")
    print("从 HuggingFace 下载预编译 RKNN 模型...")
    
    # ArcFace 模型链接 (HuggingFace)
    arcface_url = "https://huggingface.co/AuraFace/arcface-rknn/resolve/main/arcface_r100_rk3588.rknn"
    
    os.makedirs(model_dir, exist_ok=True)
    
    # 尝试下载RKNN版本
    dest = os.path.join(model_dir, "arcface.rknn")
    print(f"URL: {arcface_url}")
    print("注意: 如果下载失败,可能需要手动从 HuggingFace 下载")
    
    return False

def clone_rknn_zoo_git(dest_dir: str = "rknn_model_zoo") -> bool:
    print(f"\n=== 克隆 rknn_model_zoo 仓库 ===")
    print("git clone https://github.com/airockchip/rknn_model_zoo.git")
    
    # 检查是否有git
    git_check = os.system("which git > /dev/null 2>&1")
    if git_check != 0:
        print("git not found, trying zip download...")
        return download_rknn_model_zoo(dest_dir)
    
    if os.path.exists(dest_dir):
        print(f"Directory {dest_dir} exists, skipping clone")
        return True
    
    result = os.system(f"git clone https://github.com/airockchip/rknn_model_zoo.git {dest_dir}")
    return result == 0

def show_manual_download_guide():
    print("""
=================================================================
                    手动下载指南
=================================================================

## 方法1: 从 rknn_model_zoo 下载 (推荐)

# 克隆仓库
git clone https://github.com/airockchip/rknn_model_zoo.git
cd rknn_model_zoo/examples/RetinaFace/model

# 下载 ONNX 模型
./download_model.sh

# 转换为 RKNN (需要安装 rknn-toolkit2)
cd ../python
python convert.py ../model/RetinaFace_mobile320.onnx rk3588


## 方法2: 从 HuggingFace 下载预编译 RKNN

# ArcFace (人脸识别)
https://huggingface.co/AuraFace/arcface-rknn

# 搜索更多 RKNN 模型
https://huggingface.co/models?search=rknn


## 方法3: 直接下载 ONNX 后转换

# RetinaFace ONNX
wget https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/RetinaFace/RetinaFace_mobile320.onnx

# ArcFace ONNX
wget https://github.com/onnx/models/raw/main/vision/body_analysis/arcface/arcface_r100.onnx

# 转换为 RKNN (需要 rknn-toolkit2)
python3 << 'EOF'
from rknn.api import RKNN

model = RKNN()
model.load_onnx('./RetinaFace_mobile320.onnx')
model.build(do_quantization=True, dataset='./dataset.txt')
model.export_rknn('./retinaface.rknn')

model2 = RKNN()
model2.load_onnx('./arcface_r100.onnx')
model2.build(do_quantization=True, dataset='./dataset.txt')
model2.export_rknn('./arcface.rknn')
EOF


## RK3588 设备上安装运行时

# 方法1: apt安装
apt-get install rknn-runtime-lite2

# 方法2: 手动安装
# 下载: https://github.com/airockchip/rknn_toolkit2/releases
=================================================================
""")

def main():
    print("""
========================================
  RK3588 人脸模型下载工具
========================================
""")
    
    # 检查是否安装 git
    has_git = os.system("which git > /dev/null 2>&1") == 0
    
    print("请选择下载方式:")
    print("1. 克隆 rknn_model_zoo (包含转换脚本)")
    print("2. 仅下载 ONNX 模型 (需要自行转换)")
    print("3. 显示手动下载指南")
    print("0. 退出")
    
    choice = input("\n请输入选项: ").strip()
    
    if choice == "1":
        if clone_rknn_zoo_git():
            print("\n✓ 成功下载 rknn_model_zoo")
            print("""
下一步操作:
1. 进入目录: cd rknn_model_zoo/examples/RetinaFace
2. 下载ONNX: cd model && ./download_model.sh
3. 转换模型: cd ../python && python convert.py ../model/RetinaFace_mobile320.onnx rk3588
4. 复制模型到项目: cp ../model/RetinaFace_mobile320.rknn ../../rk3588_face/models/
            """)
        else:
            print("下载失败")
            
    elif choice == "2":
        download_retinaface_onnx()
        print("""
下一步:
1. 需要安装 rknn-toolkit2 来转换模型
2. 参考手动下载指南进行转换
            """)
            
    elif choice == "3":
        show_manual_download_guide()
        
    else:
        print("退出")

if __name__ == "__main__":
    main()