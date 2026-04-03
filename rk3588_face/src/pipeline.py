import cv2
import numpy as np
import yaml
import time
from typing import List, Optional, Tuple
from pathlib import Path

from .retinaface import RetinaFaceDetector, FaceBox, draw_faces
from .face_recognizer import FaceRecognizer
from .face_db import FaceDatabase


class RecognitionResult:
    def __init__(self, face_box: FaceBox, name: str, similarity: float, face_id: int = -1):
        self.face_box = face_box
        self.name = name
        self.similarity = similarity
        self.face_id = face_id
    
    def __repr__(self):
        return f"Result(name={self.name}, similarity={self.similarity:.3f})"


class FacePipeline:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        
        print("[INFO] Initializing Face Pipeline...")
        
        self.detector = None
        self.recognizer = None
        self.database = None
        
        self._init_models()
        self._init_database()
        
        print("[INFO] Face Pipeline initialized successfully")

    def _load_config(self, config_path: str) -> dict:
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"[WARNING] Config file not found: {config_path}, using defaults")
            return self._default_config()
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print(f"[INFO] Loaded config from: {config_path}")
        return config

    def _default_config(self) -> dict:
        return {
            'models': {
                'retinaface': {
                    'path': 'models/retinaface.rknn',
                    'input_size': [640, 640],
                    'conf_threshold': 0.5,
                    'nms_threshold': 0.4
                },
                'arcface': {
                    'path': 'models/arcface.rknn',
                    'input_size': [112, 112],
                    'embedding_size': 512
                }
            },
            'database': {
                'path': 'face_database.db',
                'similarity_threshold': 0.6
            }
        }

    def _init_models(self):
        ret_config = self.config['models']['retinaface']
        arc_config = self.config['models']['arcface']
        
        ret_path = ret_config['path']
        if not Path(ret_path).exists():
            print(f"[WARNING] RetinaFace model not found: {ret_path}")
            print("[WARNING] Running in mock mode for development")
            self.detector = self._create_mock_detector()
        else:
            self.detector = RetinaFaceDetector(
                model_path=ret_path,
                input_size=tuple(ret_config['input_size']),
                conf_threshold=ret_config.get('conf_threshold', 0.5),
                nms_threshold=ret_config.get('nms_threshold', 0.4)
            )
        
        arc_path = arc_config['path']
        if not Path(arc_path).exists():
            print(f"[WARNING] ArcFace model not found: {arc_path}")
            print("[WARNING] Running in mock mode for development")
            self.recognizer = self._create_mock_recognizer(arc_config['embedding_size'])
        else:
            self.recognizer = FaceRecognizer(
                model_path=arc_path,
                input_size=tuple(arc_config['input_size']),
                embedding_size=arc_config.get('embedding_size', 512)
            )

    def _create_mock_detector(self):
        class MockDetector:
            def __init__(self):
                print("[INFO] Using Mock RetinaFace Detector")
            
            def detect(self, img):
                h, w = img.shape[:2]
                mock_face = FaceBox(
                    x1=w*0.2, y1=h*0.2, x2=w*0.8, y2=h*0.8,
                    confidence=0.9,
                    landmarks=[(w*0.3, h*0.3), (w*0.7, h*0.3), (w*0.5, h*0.5), 
                              (w*0.3, h*0.7), (w*0.7, h*0.7)]
                )
                return [mock_face]
            
            def release(self):
                pass
        
        return MockDetector()

    def _create_mock_recognizer(self, embedding_size: int):
        class MockRecognizer:
            def __init__(self, size):
                self.embedding_size = size
                print(f"[INFO] Using Mock FaceRecognizer (embedding_size={size})")
            
            def recognize(self, img, landmarks=None):
                embedding = np.random.randn(self.embedding_size).astype(np.float32)
                embedding = embedding / (np.linalg.norm(embedding) + 1e-6)
                return embedding
            
            def release(self):
                pass
        
        return MockRecognizer(embedding_size)

    def _init_database(self):
        db_config = self.config['database']
        self.database = FaceDatabase(db_config['path'])
        self.similarity_threshold = db_config.get('similarity_threshold', 0.6)

    def process_image(self, image_path: str, draw_result: bool = True) -> List[RecognitionResult]:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Failed to load image: {image_path}")
            return []
        
        return self.process_frame(img, draw_result)

    def process_frame(self, frame: np.ndarray, draw_result: bool = True) -> List[RecognitionResult]:
        start_time = time.time()
        
        faces = self.detector.detect(frame)
        
        if not faces:
            print("[INFO] No faces detected")
            return []
        
        results = []
        for face in faces:
            x1, y1, x2, y2 = int(face.x1), int(face.y1), int(face.x2), int(face.y2)
            x1, x2 = max(0, x1), min(frame.shape[1], x2)
            y1, y2 = max(0, y1), min(frame.shape[0], y2)
            
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue
            
            embedding = self.recognizer.recognize(face_img, face.landmarks)
            
            if embedding is None:
                results.append(RecognitionResult(face, "Unknown", 0.0))
                continue
            
            match = self.database.find_best_match(embedding, self.similarity_threshold)
            
            if match:
                name, similarity, face_id = match
                results.append(RecognitionResult(face, name, similarity, face_id))
            else:
                results.append(RecognitionResult(face, "Unknown", 0.0))
        
        elapsed = (time.time() - start_time) * 1000
        print(f"[INFO] Processing time: {elapsed:.1f}ms, Faces: {len(results)}")
        
        return results

    def register_face(self, name: str, image_path: str, metadata: dict = None) -> bool:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Failed to load image: {image_path}")
            return False
        
        faces = self.detector.detect(img)
        
        if not faces:
            print("[ERROR] No face detected in the image")
            return False
        
        if len(faces) > 1:
            print(f"[WARNING] Multiple faces detected ({len(faces)}), using the first one")
        
        face = faces[0]
        
        x1, y1, x2, y2 = int(face.x1), int(face.y1), int(face.x2), int(face.y2)
        x1, x2 = max(0, x1), min(img.shape[1], x2)
        y1, y2 = max(0, y1), min(img.shape[0], y2)
        
        face_img = img[y1:y2, x1:x2]
        
        embedding = self.recognizer.recognize(face_img, face.landmarks)
        
        if embedding is None:
            print("[ERROR] Failed to extract face embedding")
            return False
        
        face_id = self.database.add_face(name, embedding, metadata)
        
        print(f"[INFO] Successfully registered face: {name} (ID: {face_id})")
        return True

    def recognize_and_draw(self, image_path: str, output_path: str = None) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] Failed to load image: {image_path}")
            return None
        
        results = self.process_frame(img, draw_result=True)
        
        names = [r.name for r in results]
        result_img = draw_faces(img, [r.face_box for r in results], names)
        
        if output_path:
            cv2.imwrite(output_path, result_img)
            print(f"[INFO] Result saved to: {output_path}")
        
        return result_img

    def get_database_stats(self) -> dict:
        return self.database.get_stats()

    def release(self):
        if self.detector:
            self.detector.release()
        if self.recognizer:
            self.recognizer.release()
        print("[INFO] Face Pipeline released")


def create_pipeline(config_path: str = "config.yaml") -> FacePipeline:
    return FacePipeline(config_path)