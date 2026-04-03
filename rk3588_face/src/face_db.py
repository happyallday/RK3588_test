import sqlite3
import numpy as np
import json
from typing import List, Optional, Tuple
import os


class FaceDatabase:
    def __init__(self, db_path: str = "face_database.db"):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_name ON faces(name)
        """)
        
        conn.commit()
        conn.close()
        
        print(f"[INFO] Face database initialized: {self.db_path}")

    def _embedding_to_bytes(self, embedding: np.ndarray) -> bytes:
        return embedding.tobytes()
    
    def _bytes_to_embedding(self, data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.float32)
    
    def add_face(self, name: str, embedding: np.ndarray, metadata: dict = None) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        embedding_bytes = self._embedding_to_bytes(embedding)
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor.execute("""
            INSERT INTO faces (name, embedding, metadata)
            VALUES (?, ?, ?)
        """, (name, embedding_bytes, metadata_json))
        
        face_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        print(f"[INFO] Added face: {name} (ID: {face_id})")
        return face_id
    
    def get_face_by_id(self, face_id: int) -> Optional[Tuple[int, str, np.ndarray, dict]]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, embedding, metadata FROM faces WHERE id = ?
        """, (face_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row is None:
            return None
        
        embedding = self._bytes_to_embedding(row[2])
        metadata = json.loads(row[3]) if row[3] else None
        
        return (row[0], row[1], embedding, metadata)
    
    def get_face_by_name(self, name: str) -> List[Tuple[int, str, np.ndarray, dict]]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, embedding, metadata FROM faces WHERE name = ?
        """, (name,))
        
        rows = cursor.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            embedding = self._bytes_to_embedding(row[2])
            metadata = json.loads(row[3]) if row[3] else None
            results.append((row[0], row[1], embedding, metadata))
        
        return results
    
    def get_all_faces(self) -> List[Tuple[int, str, np.ndarray, dict]]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, embedding, metadata FROM faces
        """)
        
        rows = cursor.fetchall()
        conn.close()
        
        results = []
        for row in rows:
            embedding = self._bytes_to_embedding(row[2])
            metadata = json.loads(row[3]) if row[3] else None
            results.append((row[0], row[1], embedding, metadata))
        
        return results
    
    def find_similar_faces(self, embedding: np.ndarray, 
                          threshold: float = 0.6, 
                          top_k: int = 10) -> List[Tuple[str, float, int]]:
        all_faces = self.get_all_faces()
        
        similarities = []
        for face_id, name, stored_embedding, _ in all_faces:
            similarity = np.dot(embedding, stored_embedding)
            if similarity >= threshold:
                similarities.append((name, float(similarity), face_id))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def find_best_match(self, embedding: np.ndarray, threshold: float = 0.6) -> Optional[Tuple[str, float, int]]:
        all_faces = self.get_all_faces()
        
        if not all_faces:
            return None
        
        best_match = None
        best_similarity = -1.0
        
        for face_id, name, stored_embedding, _ in all_faces:
            similarity = np.dot(embedding, stored_embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (name, float(similarity), face_id)
        
        if best_similarity >= threshold:
            return best_match
        
        return None
    
    def update_face(self, face_id: int, name: str = None, 
                   embedding: np.ndarray = None, metadata: dict = None) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        updates = []
        params = []
        
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        
        if embedding is not None:
            updates.append("embedding = ?")
            params.append(self._embedding_to_bytes(embedding))
        
        if metadata is not None:
            updates.append("metadata = ?")
            params.append(json.dumps(metadata))
        
        if not updates:
            return False
        
        updates.append("updated_at = CURRENT_TIMESTAMP")
        
        params.append(face_id)
        
        cursor.execute(f"""
            UPDATE faces SET {', '.join(updates)} WHERE id = ?
        """, params)
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        print(f"[INFO] Updated face ID {face_id}: {success}")
        return success
    
    def delete_face(self, face_id: int) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM faces WHERE id = ?", (face_id,))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        
        print(f"[INFO] Deleted face ID {face_id}: {success}")
        return success
    
    def delete_face_by_name(self, name: str) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM faces WHERE name = ?", (name,))
        
        count = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"[INFO] Deleted {count} face(s) with name: {name}")
        return count
    
    def get_stats(self) -> dict:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*), COUNT(DISTINCT name) FROM faces")
        total, unique = cursor.fetchone()
        
        cursor.execute("""
            SELECT name, COUNT(*) as count FROM faces 
            GROUP BY name ORDER BY count DESC
        """)
        name_counts = cursor.fetchall()
        
        conn.close()
        
        return {
            "total_faces": total,
            "unique_names": unique,
            "name_distribution": dict(name_counts)
        }
    
    def clear_all(self) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM faces")
        
        count = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"[INFO] Cleared all faces: {count} deleted")
        return count


def init_sample_database(db_path: str = "face_database.db", embedding_size: int = 512):
    db = FaceDatabase(db_path)
    
    sample_embeddings = {
        "person1": np.random.randn(embedding_size).astype(np.float32),
        "person2": np.random.randn(embedding_size).astype(np.float32),
        "person3": np.random.randn(embedding_size).astype(np.float32),
    }
    
    for name, embedding in sample_embeddings.items():
        embedding = embedding / (np.linalg.norm(embedding) + 1e-6)
        db.add_face(name, embedding, {"note": "sample data"})
    
    stats = db.get_stats()
    print(f"[INFO] Sample database stats: {stats}")
    
    return db