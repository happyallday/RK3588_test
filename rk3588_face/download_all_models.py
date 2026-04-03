#!/usr/bin/env python3
"""
模型下载脚本 - 自动下载人脸检测识别所需的ONNX模型
"""

import os
import sys
import urllib.request
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

MODEL_DIR = "rk3588_face/models/onnx"
os.makedirs(MODEL_DIR, exist_ok=True)

def download_file(url: str, dest: str) -> bool:
    print(f"Downloading: {url}")
    print(f"  -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        print(f"  OK! ({size/1024/1024:.1f} MB)")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

def main():
    print("=" * 50)
    print("  RK3588 人脸模型下载工具")
    print("=" * 50)
    
    models = []
    
    # RetinaFace - 已下载
    retinaface_path = f"{MODEL_DIR}/RetinaFace_mobile320.onnx"
    if os.path.exists(retinaface_path) and os.path.getsize(retinaface_path) > 1000000:
        print(f"[已存在] RetinaFace: {retinaface_path}")
    else:
        url = "https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/RetinaFace/RetinaFace_mobile320.onnx"
        if download_file(url, retinaface_path):
            models.append("RetinaFace")
        else:
            print("[跳过] RetinaFace 下载失败")
    
    # ArcFace - 需要手动下载
    print("\n" + "=" * 50)
    print("ArcFace 模型需要手动下载:")
    print("=" * 50)
    print("""
由于网络限制,请手动下载 ArcFace ONNX 模型:

方法1: 从 HuggingFace 下载
  URL: https://huggingface.co/garavv/arcface-onnx/resolve/main/arcface.onnx
  保存为: rk3588_face/models/onnx/arcface.onnx

方法2: 从 InsightFace 下载
  # 安装 insightface
  pip install insightface
  
  # 运行Python获取模型
  python3 -c "
  from insightface.model_zoo import get_model
  model = get_model('buffalo_l')
  # 模型会下载到 ~/.insightface/
  "

方法3: 从 OpenVINO 下载
  URL: https://storage.openvinotool.org/repositories/omz/models_public/face-recognition-resnet100-arcface/face-recognition-resnet100-arcface-onnx.tar.gz
  解压后得到 arcface_r100.onnx

方法4: 使用 InspireFace (推荐,无需下载模型)
  pip install inspireface
  # InspireFace 内置模型,无需手动下载
""")
    
    print("\n" + "=" * 50)
    print("  下载完成!")
    print("=" * 50)
    print(f"\n当前模型目录: {MODEL_DIR}")
    os.system(f"ls -la {MODEL_DIR}")
    
    print("""
下一步:
1. 安装 rknn-toolkit2 (x86 Linux):
   pip install rknn-toolkit2

2. 转换模型:
   python3 convert_model.py --model retinaface \\
       --input models/onnx/RetinaFace_mobile320.onnx \\
       --output models/retinaface.rknn

3. 复制到 RK3588 设备:
   scp models/*.rknn user@rk3588:/path/to/models/

4. 或者直接使用 InspireFace (推荐):
   pip install inspireface
   python3 inspireface_demo.py
""")

if __name__ == "__main__":
    main()