import cv2
import numpy as np
from typing import List, Tuple, Optional
from .rknpu_utils import RKNNWrapper


class FaceBox:
    def __init__(self, x1: float, y1: float, x2: float, y2: float, 
                 confidence: float = 1.0, landmarks: List[Tuple[float, float]] = None):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.confidence = confidence
        self.landmarks = landmarks or []
    
    @property
    def width(self):
        return self.x2 - self.x1
    
    @property
    def height(self):
        return self.y2 - self.y1
    
    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def area(self):
        return self.width * self.height
    
    def __repr__(self):
        return f"FaceBox(conf={self.confidence:.2f}, size={self.width:.0f}x{self.height:.0f}, landmarks={len(self.landmarks)})"


class RetinaFaceDetector:
    def __init__(self, model_path: str, input_size: Tuple[int, int] = (640, 640),
                 conf_threshold: float = 0.5, nms_threshold: float = 0.4):
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        print(f"[INFO] Initializing RetinaFace detector with model: {model_path}")
        self.model = RKNNWrapper(model_path)
        
        self.mean = np.array([0.485, 0.406, 0.456], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        print(f"[INFO] RetinaFace initialized: input_size={input_size}, conf={conf_threshold}, nms={nms_threshold}")

    def preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img.shape[:2]
        
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        resized = cv2.resize(img, (new_w, new_h))
        
        padded = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self.mean) / self.std
        
        input_tensor = normalized.transpose(2, 0, 1).astype(np.float32)
        
        return input_tensor, scale, (new_w, new_h)

    def postprocess(self, outputs: List[np.ndarray], scale: float, 
                   orig_shape: Tuple[int, int]) -> List[FaceBox]:
        if len(outputs) < 3:
            return []
        
        loc = outputs[0]
        conf = outputs[1]
        landms = outputs[2]
        
        h, w = orig_shape
        faces = []
        
        conf = conf[0]
        for i in range(conf.shape[0]):
            if conf[i, 1] < self.conf_threshold:
                continue
            
            cx, cy, bw, bh = loc[i]
            
            x1 = (cx - bw / 2) / scale
            y1 = (cy - bh / 2) / scale
            x2 = (cx + bw / 2) / scale
            y2 = (cy + bh / 2) / scale
            
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            
            landmarks = []
            if landms is not None and landms.shape[0] > i:
                lm = landms[i]
                for j in range(5):
                    lx = lm[j * 2] / scale
                    ly = lm[j * 2 + 1] / scale
                    landmarks.append((max(0, min(lx, w)), max(0, min(ly, h))))
            
            faces.append(FaceBox(x1, y1, x2, y2, conf[i, 1], landmarks))
        
        faces = self._nms(faces)
        
        return faces

    def _nms(self, faces: List[FaceBox]) -> List[FaceBox]:
        if not faces:
            return []
        
        faces = sorted(faces, key=lambda f: f.confidence, reverse=True)
        
        keep = []
        while faces:
            best = faces.pop(0)
            keep.append(best)
            
            faces = [f for f in faces if self._iou(f, best) < self.nms_threshold]
        
        return keep

    def _iou(self, box1: FaceBox, box2: FaceBox) -> float:
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = box1.area
        area2 = box2.area
        
        return inter / (area1 + area2 - inter + 1e-6)

    def detect(self, img: np.ndarray) -> List[FaceBox]:
        if img is None or img.size == 0:
            print("[ERROR] Invalid image input")
            return []
        
        input_tensor, scale, _ = self.preprocess(img)
        
        outputs = self.model.infer(input_tensor)
        
        faces = self.postprocess(outputs, scale, (img.shape[0], img.shape[1]))
        
        print(f"[INFO] Detected {len(faces)} face(s)")
        return faces

    def release(self):
        if self.model:
            self.model.release()


def draw_faces(img: np.ndarray, faces: List[FaceBox], names: List[str] = None) -> np.ndarray:
    result = img.copy()
    
    for i, face in enumerate(faces):
        color = (0, 255, 0) if i >= len(names) or names[i] is None else (0, 0, 255)
        
        cv2.rectangle(result, (int(face.x1), int(face.y1)), 
                     (int(face.x2), int(face.y2)), color, 2)
        
        label = f"{i+1}: {names[i] if names and names[i] else 'Unknown'}"
        cv2.putText(result, label, (int(face.x1), int(face.y1) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        for j, (lx, ly) in enumerate(face.landmarks):
            cv2.circle(result, (int(lx), int(ly)), 3, (255, 255, 0), -1)
    
    return result