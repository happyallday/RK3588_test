import cv2
import numpy as np
from typing import List, Optional, Tuple
from .rknpu_utils import RKNNWrapper


class FaceRecognizer:
    def __init__(self, model_path: str, input_size: Tuple[int, int] = (112, 112),
                 embedding_size: int = 512):
        self.input_size = input_size
        self.embedding_size = embedding_size
        
        print(f"[INFO] Initializing FaceRecognizer with model: {model_path}")
        self.model = RKNNWrapper(model_path)
        
        self.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        
        print(f"[INFO] FaceRecognizer initialized: input_size={input_size}, embedding={embedding_size}")

    def preprocess(self, face_img: np.ndarray) -> np.ndarray:
        if face_img.shape[:2] != (self.input_size[1], self.input_size[0]):
            face_img = cv2.resize(face_img, (self.input_size[0], self.input_size[1]))
        
        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self.mean) / self.std
        
        input_tensor = normalized.transpose(2, 0, 1).astype(np.float32)
        
        return input_tensor

    def align_face(self, img: np.ndarray, landmarks: List[Tuple[float, float]]) -> Optional[np.ndarray]:
        if len(landmarks) != 5:
            return None
        
        src_points = np.array(landmarks, dtype=np.float32)
        
        dst_size = self.input_size[0]
        dst_points = np.array([
            [dst_size * 0.3107, dst_size * 0.4602],
            [dst_size * 0.6893, dst_size * 0.4602],
            [dst_size * 0.5000, dst_size * 0.6400],
            [dst_size * 0.3493, dst_size * 0.7800],
            [dst_size * 0.6507, dst_size * 0.7800]
        ], dtype=np.float32)
        
        transform = cv2.estimateAffinePartial2D(src_points, dst_points)[0]
        
        if transform is None:
            return None
        
        aligned = cv2.warpAffine(img, transform, (dst_size, dst_size), 
                                 flags=cv2.INTER_LINEAR, 
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
        
        return aligned

    def recognize(self, face_img: np.ndarray, landmarks: List[Tuple[float, float]] = None) -> Optional[np.ndarray]:
        if face_img is None or face_img.size == 0:
            return None
        
        if landmarks is not None:
            aligned = self.align_face(face_img, landmarks)
            if aligned is not None:
                face_img = aligned
        
        input_tensor = self.preprocess(face_img)
        
        outputs = self.model.infer(input_tensor)
        
        if outputs is None or len(outputs) == 0:
            return None
        
        embedding = outputs[0]
        
        if len(embedding.shape) > 1:
            embedding = embedding[0]
        
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)
        
        return embedding.astype(np.float32)

    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        return np.dot(feat1, feat2)

    def release(self):
        if self.model:
            self.model.release()


def load_face_image(image_path: str) -> Optional[np.ndarray]:
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Failed to load image: {image_path}")
        return None
    return img


def save_detection_result(img: np.ndarray, face, name: str, save_path: str) -> bool:
    x1, y1, x2, y2 = int(face.x1), int(face.y1), int(face.x2), int(face.y2)
    face_crop = img[max(0, y1):min(img.shape[0], y2), max(0, x1):min(img.shape[1], x2)]
    
    cv2.imwrite(save_path, face_crop)
    print(f"[INFO] Saved face crop to: {save_path}")
    return True