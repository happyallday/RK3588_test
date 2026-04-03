#!/usr/bin/env python3
"""
InspireFace 版本的人脸检测识别 (推荐用于RK3588)
直接使用 pip 安装的 inspireface 库,无需手动转换模型
"""

import cv2
import numpy as np
import inspireface as isf
from typing import List, Tuple, Optional
import os


class InspireFaceDetector:
    def __init__(self, enable_recognition: bool = True):
        print("[INFO] Initializing InspireFace...")
        
        opt = isf.HF_ENABLE_NONE
        if enable_recognition:
            opt = isf.HF_ENABLE_FACE_RECOGNITION
        
        self.session = isf.InspireFaceSession(
            opt=opt,
            detect_mode=isf.HF_DETECT_MODE_ALWAYS_DETECT
        )
        
        print(f"[INFO] InspireFace session created")
        print(f"  - Face detection: Enabled")
        print(f"  - Face recognition: {'Enabled' if enable_recognition else 'Disabled'}")

    def detect(self, image: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        faces = self.session.face_detection(image)
        
        results = []
        for face in faces:
            location = face.location
            landmarks = face.landmark
            
            x1, y1, x2, y2 = location
            face_crop = image[int(y1):int(y2), int(x1):int(x2)]
            
            confidence = face.score
            results.append((location, landmarks, confidence))
        
        return results

    def extract_feature(self, image: np.ndarray, face_location: np.ndarray) -> Optional[np.ndarray]:
        faces = self.session.face_detection(image)
        
        if not faces:
            return None
        
        for face in faces:
            if np.allclose(face.location, face_location, atol=5):
                feature = self.session.face_feature_extraction(image, face)
                return feature
        
        return None


class FaceDatabase:
    def __init__(self, db_path: str = "face_database_inspire.db"):
        self.db_path = db_path
        self.faces = []
        self._load()
    
    def _load(self):
        if os.path.exists(self.db_path):
            import pickle
            with open(self.db_path, 'rb') as f:
                self.faces = pickle.load(f)
            print(f"[INFO] Loaded {len(self.faces)} faces from database")
    
    def save(self):
        import pickle
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.faces, f)
    
    def add_face(self, name: str, feature: np.ndarray):
        self.faces.append({"name": name, "feature": feature})
        self.save()
        print(f"[INFO] Added face: {name}")
    
    def find_similar(self, feature: np.ndarray, threshold: float = 0.6) -> Optional[Tuple[str, float]]:
        best_match = None
        best_score = -1.0
        
        for face in self.faces:
            similarity = np.dot(feature, face["feature"])
            if similarity > best_score:
                best_score = similarity
                best_match = face["name"]
        
        if best_score >= threshold:
            return (best_match, float(best_score))
        
        return None


def register_face(detector: InspireFaceDetector, db: FaceDatabase, image_path: str, name: str):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot load image: {image_path}")
        return False
    
    faces = detector.session.face_detection(img)
    
    if not faces:
        print("[ERROR] No face detected")
        return False
    
    feature = detector.session.face_feature_extraction(img, faces[0])
    db.add_face(name, feature)
    
    return True


def recognize_face(detector: InspireFaceDetector, db: FaceDatabase, image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot load image: {image_path}")
        return []
    
    faces = detector.session.face_detection(img)
    
    results = []
    for face in faces:
        feature = detector.session.face_feature_extraction(img, face)
        
        match = db.find_similar(feature)
        
        if match:
            name, score = match
            print(f"[RESULT] {name}: {score:.3f}")
        else:
            print(f"[RESULT] Unknown")
        
        results.append((face.location, match))
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='InspireFace 人脸识别')
    parser.add_argument('--register', type=str, help='注册: name:image_path')
    parser.add_argument('--recognize', type=str, help='识别图片路径')
    parser.add_argument('--db', default='face_database_inspire.db', help='数据库路径')
    
    args = parser.parse_args()
    
    detector = InspireFaceDetector(enable_recognition=True)
    db = FaceDatabase(args.db)
    
    if args.register:
        parts = args.register.split(':')
        if len(parts) != 2:
            print("格式: name:image_path")
            return 1
        
        name, image_path = parts
        register_face(detector, db, image_path, name)
    
    if args.recognize:
        recognize_face(detector, db, args.recognize)
    
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)