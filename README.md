# RK3588 Face Detection & Recognition

基于Rockchip RK3588 NPU的人脸检测与识别系统，支持RetinaFace人脸检测和ArcFace人脸识别。

## 功能特性

- **人脸检测**: RetinaFace (640x640输入, 5点关键点)
- **人脸识别**: ArcFace (112x112输入, 512维特征向量)
- **人脸库管理**: SQLite本地存储,支持注册/删除/查询
- **多种后端**: 支持RKNPU和InspireFace两种方案
- **命令行工具**: 简单易用的CLI接口

## 项目结构

```
RK3588_test/
├── rk3588_face/            # 主项目目录
│   ├── models/             # 模型文件
│   │   └── onnx/          # ONNX模型(需转换)
│   │       └── RetinaFace_mobile320.onnx
│   ├── src/                # 源码
│   │   ├── pipeline.py    # 主流程
│   │   ├── retinaface.py # RetinaFace检测器
│   │   ├── face_recognizer.py  # ArcFace识别器
│   │   ├── face_db.py    # SQLite人脸数据库
│   │   └── rknpu_utils.py  # RKNPU推理封装
│   ├── config.yaml       # 配置文件
│   ├── main.py           # CLI主程序
│   ├── inspireface_demo.py  # InspireFace演示
│   ├── convert_model.py  # ONNX转RKNN工具
│   └── requirements.txt  # Python依赖
├── README.md             # 项目说明
└── .gitignore
```

## 快速开始

### 方式一: InspireFace (推荐,最简单)

```bash
# 1. 安装依赖
pip install inspireface opencv-python

# 2. 注册人脸
python3 rk3588_face/inspireface_demo.py --register "张三:photo.jpg"

# 3. 识别图片
python3 rk3588_face/inspireface_demo.py --recognize test.jpg
```

### 方式二: RKNPU (需要模型转换)

```bash
# 1. 安装依赖
pip install opencv-python numpy pyyaml

# RK3588设备上还需安装:
# pip install rknn-runtime-lite2

# 2. 转换模型(需要rknn-toolkit2)
python3 rk3588_face/convert_model.py \
    --model retinaface \
    --input rk3588_face/models/onnx/RetinaFace_mobile320.onnx \
    --output rk3588_face/models/retinaface.rknn

# 3. 运行
python3 rk3588_face/main.py --register "张三:photo.jpg"
python3 rk3588_face/main.py --recognize test.jpg
```

## CLI命令

```bash
# 注册新人脸
python3 main.py --register "姓名:图片路径"

# 识别人脸
python3 main.py --recognize 图片路径 --output 结果图片路径

# 查看数据库统计
python3 main.py --stats

# 指定配置文件
python3 main.py --config custom.yaml --recognize test.jpg
```

## 模型获取

### 已下载模型
- `models/onnx/RetinaFace_mobile320.onnx` (1.7MB) ✅

### ArcFace模型下载

由于网络限制,ArcFace模型需要手动下载:

1. **HuggingFace**: https://huggingface.co/garavv/arcface-onnx
2. **InsightFace**:
   ```bash
   pip install insightface
   python -c "from insightface.model_zoo import get_model; get_model('buffalo_l')"
   ```
3. **OpenVINO**: https://docs.openvino.ai/

下载后保存到: `rk3588_face/models/onnx/arcface.onnx`

## 配置说明

编辑 `config.yaml`:

```yaml
models:
  retinaface:
    rknn_path: "models/retinaface.rknn"  # RKNN模型路径
    input_size: [640, 640]
    conf_threshold: 0.5
    
  arcface:
    rknn_path: "models/arcface.rknn"
    input_size: [112, 112]
    embedding_size: 512

database:
  path: "face_database.db"
  similarity_threshold: 0.6  # 相似度阈值
```

## 技术规格

| 项目 | 参数 |
|------|------|
| 人脸检测 | RetinaFace, 640x640, 5点关键点 |
| 人脸识别 | ArcFace, 112x112, 512维embedding |
| 相似度阈值 | 0.6 (余弦相似度) |
| 数据库 | SQLite |

## 性能参考

| 模型 | 平台 | 性能 |
|------|------|------|
| RetinaFace | RK3588 NPU | ~20-30 FPS |
| ArcFace | RK3588 NPU | ~50-100ms/face |
| 完整Pipeline | RK3588 NPU | ~15-25 FPS |

## 参考资源

- [Rockchip rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo)
- [InspireFace](https://github.com/HyperInspire/InspireFace)
- [InspireFace PyPI](https://pypi.org/project/inspireface/)
- [AuraFace RKNN](https://huggingface.co/AuraFace/arcface-rknn)

## License

MIT License