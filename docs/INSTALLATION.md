# 安装与环境复现

本发布包以 CPython 3.11 为正式环境。`pyproject.toml` 提供 wheel 元数据和 CLI，`constraints/research_prototype_py311.txt` 固定本次验证过的直接依赖版本。

## 从源码安装

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -c constraints/research_prototype_py311.txt -e .
i-predictor-preflight --constraints constraints/research_prototype_py311.txt
```

PyTorch 的 CPU/CUDA wheel 必须按目标机器单独选择，但基础版本必须是 `2.11.0`；preflight 允许 `+cu128` 一类本地 accelerator 后缀，不允许基础版本漂移。

## 构建 wheel

```powershell
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir outputs/wheelhouse
```

安装后提供：

- `i-predictor-preflight`：检查 Python 与直接依赖锁。
- `i-predictor-assets`：校验本地 checkpoint、数据与证据资产。
- `i-predictor-predict`：从标准 `FrameDetections` JSONL 推理。

## 外部资产恢复

源码归档不包含 `datasets/`、`outputs/`、checkpoint 或视频。恢复后先执行：

```powershell
i-predictor-assets --manifest release/asset_manifest.yaml --scope minimal
i-predictor-assets --manifest release/asset_manifest.yaml --scope serving_demo
i-predictor-assets --manifest release/asset_manifest.yaml --scope strict
```

`minimal` 只要求当前默认 checkpoint；`serving_demo` 追加一个固定场景；`strict` 校验完整回归、idsafe 训练/选择证据和人工核验摘要。本次严格清单包含 20 个 SHA-256 对象。

部分公开素材只能按 tracked recipe 重建，部分 checkpoint 只能从授权的本地资产库恢复。仓库尚未声明公共开源许可证；对外分发源码、权重或数据前必须由项目所有者单独确认许可。

本环境锁用于研究复现，不构成生产部署或安全认证环境。
