# RK3588 Face Detection & Recognition

基于RK3588 NPU的人脸检测与识别系统，使用RetinaFace进行人脸检测，ArcFace进行人脸识别。

## 项目结构

```
rk3588_face/
├── models/               # RKNN模型目录
│   ├── retinaface.rknn  # 人脸检测模型
│   └── arcface.rknn     # 人脸识别模型
├── src/
│   ├── rknpu_utils.py   # RKNPU推理封装
│   ├── retinaface.py    # RetinaFace检测器
│   ├── face_recognizer.py  # ArcFace识别器
│   ├── face_db.py       # SQLite人脸数据库
│   └── pipeline.py      # 检测识别主流程
├── config.yaml          # 配置文件
├── main.py              # 主程序入口
└── download_models.py   # 模型下载指南
```

## 快速开始

### 1. 安装依赖

在RK3588设备上安装:
```bash
pip install -r requirements.txt

# 安装RKNPU运行时
apt-get install rknn-runtime-lite2
```

### 2. 准备模型

运行下载指南获取模型:
```bash
python download_models.py
```

模型存放位置:
- `models/retinaface.rknn` - 人脸检测模型
- `models/arcface.rknn` - 人脸识别模型

### 3. 运行示例

注册新人脸:
```bash
python main.py --register "张三:photo.jpg"
```

识别图片:
```bash
python main.py --recognize test.jpg --output result.jpg
```

查看数据库统计:
```bash
python main.py --stats
```

## 使用方法

```python
from src.pipeline import FacePipeline

# 初始化pipeline
pipeline = FacePipeline("config.yaml")

# 注册人脸
pipeline.register_face("张三", "photo.jpg")

# 识别图片
results = pipeline.process_image("test.jpg")
for r in results:
    print(f"Name: {r.name}, Similarity: {r.similarity:.3f}")

# 释放资源
pipeline.release()
```

## 技术规格

- **人脸检测**: RetinaFace (640x640输入, 5点关键点)
- **人脸识别**: ArcFace (112x112输入, 512维特征向量)
- **相似度阈值**: 0.6 (余弦相似度)
- **数据库**: SQLite

## 性能参考

- RetinaFace on RK3588: ~20-30 FPS
- ArcFace推理: ~50-100ms/face
- 完整pipeline: ~15-25 FPS

## 参考资源

- [Rockchip rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo)
- [AuraFace-RKNN](https://huggingface.co/AuraFace/arcface-rknn)
- [InspireFace](https://github.com/InspireFace/InspireFace)