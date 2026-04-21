# 开源视频 / 行车数据（除 AV2、KITTI、MOT 外可扩展来源）

本文列出与 **i-predictor 像素域伪标签训练**（YOLO → `motion_samples.jsonl`）相衔接的公开资源。**下载与商用以各数据集官网与 License 为准**，本仓库不镜像大文件。

---

## A 类：仓库已脚本化、体积小（适合先跑）

| 来源 | 内容 | 许可 / 说明 | 本仓库用法 |
|------|------|-------------|------------|
| **Mixkit 交通/城市短片** | 多条 720p mp4 直链 | [Mixkit Video Free License](https://mixkit.co/license/#videoFree) | `scripts/build_mixkit_open_video_pack.py` 批量下载 + `public_video_to_motion_finetune.py` 逻辑生成合并 JSONL；或单条 `scripts/public_video_to_motion_finetune.py --download-default` |

---

## B 类：学术界常用、需自行下载（视频或帧序列）

| 数据集 | 规模与形态 | 许可要点 | 接入思路 |
|--------|------------|----------|----------|
| **[BDD100K](https://doc.bdd100k.com/)** | 大规模驾驶视频 + 检测/跟踪/车道等多任务标注 | UC 研究/非商业等条款，见官网 *License*；商业需另议 | 下载 **100k 视频**或子集 → 抽帧或短 clip → 可用 **官方 box 轨迹** 转 JSONL（需自写转换）或仅用视频走 **YOLO 伪标签** 与现流水线一致 |
| **[JAAD](https://github.com/ykotseruba/JAAD)** | 行人过街相关短视频 + 行为标注 | **MIT**（代码仓常见说明）；视频包约数 GB | 解压视频 → `public_video_to_motion_finetune.py --video ...`；行人场景多，可与 MOT 互补 |
| **[PIE](https://github.com/aras62/PIE)** | 车载行人意图/轨迹 | 见项目页与论文引用要求 | 同 JAAD：视频 + YOLO 伪标签或利用其标注转 JSONL |
| **[Waymo Open Dataset](https://waymo.com/open/)** | 多传感器 + 高质量轨迹 | 需注册与使用协议 | 偏工程量大；适合有精力时做 **相机 + 真值轨迹** 对齐转换，而非仅伪标签 |
| **[nuScenes](https://www.nuscenes.org/)** | 多相机 + 3D 检测/跟踪 | 需注册 | 同 Waymo，适合后续 **BEV/米制** 扩展，与当前像素 JSONL 需单独转换脚本 |
| **[HighD](https://www.highd-dataset.com/)** | 德国高速公路车辆轨迹（非原始消费视频为主） | 研究用登记下载 | 轨迹可转「类 KITTI」平面运动；与车载前视像素域有差异 |
| **[Cityscapes](https://www.cityscapes-dataset.com/)** | 街景序列帧 | 研究许可 | 多为语义/实例；可做 **帧序列 + YOLO** 伪标签，体量大需筛选 |

---

## C 类：与现流水线对齐的推荐路径

1. **最快**：跑 **`scripts/build_mixkit_open_video_pack.py`**（多场景、可合并、可训）。  
2. **要多样性**：按上表自行下载 **JAAD / BDD100K 子集**，用 **`scripts/public_video_to_motion_finetune.py --video <path>`** 逐段生成 `motion_samples.jsonl`，再用 **`scripts/merge_motion_samples_jsonl.py`** 合并。  
3. **训练**：合并后的 JSONL 配 `split_mode: random`（或 `by_session` 且 **≥2 个 session_id**），用 **`configs/default_motion_predictor.yaml`** 或生成的 finetune yaml 开训（可选 `--resume-from` 已有 v2 权重）；参见 `docs/PUBLIC_VIDEO_PIPELINE.md`。

---

## 引用

在论文或报告中使用上述数据时，请引用各数据集官方 **BibTeX** 与 **Terms of Use**。
