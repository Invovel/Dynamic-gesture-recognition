# Gestures 手部权重

本机目录为 D:\Gestures\Models。各子目录只保存对应的权重。原片、快照及派生结果留在 Database。权重不提交到 Git。[manifest.json](manifest.json) 记录相对路径、来源、字节数和本地 SHA-256。哈希用于复查文件变动，不代表发布者签名。

|调用名|权重|输入及用途|
|---|---|---|
|mediapipe|Google Hand Landmarker float16 v1|整图输入。当前 teacher 和 video_db 使用此模型，兼容旧 References 目录。|
|rtmpose|[OpenMMLab RTMPose-m Hand5](https://mmpose.readthedocs.io/en/latest/model_zoo/hand_2d_keypoint.html#hand5-dataset)|需要先定位手部区域，仿射至 256×256。记录变换以便将 21 个点映射回原图。|
|yolo|[vbalab YOLO26s-Pose Hands](https://github.com/vbalab/YOLO26s-pose-hands)|社区手部微调权重，检查点记录 Ultralytics 8.4.12 和 21×3。第三项为关键点置信度，不能与 MediaPipe 的 z 坐标比较。|

在 `current` 目录运行 `python -m pc.model_paths` 可校验全部权重并打印绝对路径。Python 3.11 及以上可直接取单个路径。

~~~python
from pc.model_paths import model_path

mp_task = model_path("mediapipe")
rt_checkpoint = model_path("rtmpose")
yolo_checkpoint = model_path("yolo")
~~~

路径检查不执行检查点中的代码。RTMPose 和 YOLO 尚未接入批处理。后续应按模型、权重哈希、预处理版本和帧编号分别保存预测结果。
