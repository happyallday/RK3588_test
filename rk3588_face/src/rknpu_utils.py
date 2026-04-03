import numpy as np
import os
from typing import List, Tuple, Optional


class RKNNWrapper:
    def __init__(self, model_path: str, device_id: str = ""):
        self.model_path = model_path
        self.device_id = device_id
        self.model = None
        self.input_tensor = None
        self.output_tensors = None
        self._try_init_rknn()

    def _try_init_rknn(self):
        try:
            from rknn.api import RKNN
            self._init_rknn()
        except ImportError:
            try:
                from rknn.lite import RKNNLite
                self._init_rknn_lite()
            except ImportError:
                print("[WARNING] RKNPU not available, using mock mode for development")
                self._init_mock()

    def _init_rknn(self):
        from rknn.api import RKNN
        self.rknn = RKNN()
        print(f"[INFO] Loading RKNN model: {self.model_path}")
        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load RKNN model: {ret}")
        
        ret = self.rknn.init_runtime(core_mask="RKNN_NPU_CORE_0_1_2")
        if ret != 0:
            raise RuntimeError(f"Failed to init runtime: {ret}")
        print("[INFO] RKNN runtime initialized successfully")

    def _init_rknn_lite(self):
        from rknn.lite import RKNNLite
        self.rknn = RKNNLite()
        print(f"[INFO] Loading RKNN model (lite): {self.model_path}")
        self.rknn.load_rknn(self.model_path)
        self.rknn.init_runtime()
        print("[INFO] RKNN lite runtime initialized")

    def _init_mock(self):
        print("[INFO] Running in MOCK mode - no actual inference")
        self.mock_mode = True

    def infer(self, input_data: np.ndarray) -> List[np.ndarray]:
        if hasattr(self, 'mock_mode') and self.mock_mode:
            return self._mock_infer(input_data)
        
        if hasattr(self, 'rknn') and hasattr(self.rknn, 'infer'):
            outputs = self.rknn.infer([input_data])
            return outputs if isinstance(outputs, list) else [outputs]
        raise RuntimeError("RKNN not initialized")

    def _mock_infer(self, input_data: np.ndarray) -> List[np.ndarray]:
        mock_output = np.random.randn(1, 100).astype(np.float32)
        return [mock_output]

    def get_input_tensor(self) -> Optional[np.ndarray]:
        return self.input_tensor

    def get_output_tensors(self) -> Optional[List[np.ndarray]]:
        return self.output_tensors

    def release(self):
        if hasattr(self, 'rknn') and self.rknn:
            try:
                self.rknn.release()
            except:
                pass
        print("[INFO] RKNN resources released")