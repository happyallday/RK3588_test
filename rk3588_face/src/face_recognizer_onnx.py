#!/usr/bin/env python3
"""
ONNX Runtime 版本的人脸识别 (用于没有RKNN的情况)
可以直接在x86电脑上运行测试
"""

import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional


class ONNXFaceRecognizer:
    def __init__(self, model_path: str, input_size: Tuple[int, int] = (112, 112)):
        self.input_size = input_size
        print(f"[INFO] Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        print("[INFO] ONNX model loaded successfully")

    def preprocess(self, face_img: np.ndarray) -> np.ndarray:
        if face_img.shape[:2] != self.input_size:
            face_img = cv2.resize(face_img, self.input_size)
        
        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        normalized = (rgb - mean) / mean
        return normalized.transpose(2, 0, 1).astype(np.float32)

    def align_face(self, img: np.ndarray, landmarks: List[Tuple[float, float]]) -> Optional[np.ndarray]:
        if len(landmarks) != 5:
            return None
        
        dst_points = np.array([
            [34.0, 51.0],
            [77.0, 51.0],
            [55.0, 71.0],
            [39.0, 86.0],
            [70.0, 86.0]
        ], dtype=np.float32)
        
        src_points = np.array(landmarks, dtype=np.float32)
        
        transform = cv2.estimateAffinePartial2D(src_points, dst_points)[0]
        if transform is None:
            return None
        
        aligned = cv2.warpAffine(img, transform, self.input_size, 
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
        return aligned

    def recognize(self, face_img: np.ndarray, landmarks: List[Tuple[float, float]] = None) -> Optional[np.ndarray]:
        if landmarks:
            aligned = self.align_face(face_img, landmarks)
            if aligned is not None:
                face_img = aligned
        
        input_tensor = self.preprocess(face_img)
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        output = self.session.run(None, {'input': input_tensor})[0]
        embedding = output[0]
        
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)


def download_arcface_onnx():
    """下载ArcFace ONNX模型"""
    import os
    import urllib.request
    import ssl
    
    ssl._create_default_https_context = ssl._create_unverified_context
    
    model_dir = "rk3588_face/models/onnx"
    os.makedirs(model_dir, exist_ok=True)
    dest = f"{model_dir}/arcface.onnx"
    
    if os.path.exists(dest):
        print(f"Model already exists: {dest}")
        return dest
    
    # 尝试多个下载源
    urls = [
        "https://github.com/onnx/models/raw/main/vision/body_analysis/arcface/arcface_r100.onnx",
    ]
    
    for url in urls:
        try:
            print(f"Trying: {url}")
            urllib.request.urlretrieve(url, dest)
            print(f"Downloaded: {dest}")
            return dest
        except Exception as e:
            print(f"Failed: {e}")
            continue
    
    print("""
请手动下载 ArcFace 模型:
1. 访问: https://github.com/onnx/models/tree/main/vision/body_analysis/arcface
2. 下载 arcface_r100.onnx
3. 保存到: rk3588_face/models/onnx/arcface.onnx
""")
    return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='ONNX Face Recognition')
    parser.add_argument('--download', action='store_true', help='Download ArcFace model')
    
    args = parser.parse_args()
    
    if args.download:
        download_arcface_onnx()