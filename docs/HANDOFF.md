# 项目交接说明

更新时间：2026-07-16

## 一句话结论

研究原型发布工程已在 `research-prototype-release` 分支完成并合入 `main`。M1 已通过严格门禁；M2 新 idsafe 候选被验证集固定规则拒绝并封存，未接触 test。正式默认仍是历史 `bytetrack_public_v2`。本项目为大创研究项目，不对外开源分发。任何后续工作都不得把被拒候选注册为 serving profile，也不得自动填写人工核验。

## 关键版本与证据

- idsafe 数据 manifest：`9b02d63b77355ac188c6685e29b51b7c3446a82b91c940f5bb029a620d62fd2b`
- split manifest：`fa4eff5bf1b4e2f2602393c1209c73518edc3fa3627b23817331f3a3a531a87c`
- rejected candidate bundle：`6bcf60fa56b24c7565a64d300609bf3d2952c8e0b5b24ab4c7bb37b653abfb09`
- candidate checkpoint：`e7054e7e500d13f93653c4a17e36e04c98834a20adde01e7821478ae5f1970b2`
- selection evaluation：`37a0b2cab1d104ff6dc2e4b66c613c16a1b3e9408c74cd8afe155fe2d52cb870`
- selection decision：`d82dd563dcea69dfbb702c72b7ca20ec76a547c614e0bb5069fb643dd03814d2`
- staging manifest：`cf87930f2d56ef4498ffe6242fde9f8230c9040f71c094d3596626152431d411`
- staging run：`idsafe_stage_20260716T161128Z`

选择失败项：overall FDE、crowded/mixed-traffic FDE、matched-retention FDE。候选优于常速度不等于优于已发布模型。

## 发布工程新增

- `pyproject.toml`：wheel 与 `i-predictor-*` CLI。
- `constraints/research_prototype_py311.txt`、`src/preflight.py`：正式环境锁与检查。
- `release/asset_manifest.yaml`、`scripts/verify_release_assets.py`：ignored/local 资产恢复审计。
- `src/serving/features.py`：显式 `legacy_zero_context_v1`，预测 metadata 与 runtime stats 均披露。
- `configs/examples/homography_synthetic_demo.yaml`：接口回归，不是真实相机标定。
- `src/integration/adapter.py`、`examples/upstream_queue_demo.py`：上游队列参考接入。
- `scripts/generate_research_demo.py`：自包含展示面板。
- `scripts/build_research_release.py`、`scripts/verify_research_release.py`：源码归档、wheel、证据与 terminal manifest。

## 禁止误读

- 不把 `candidate_rejected_m2_blocked` 改写成“idsafe 模型已发布”。
- 不读取 idsafe test 来调阈值或重选当前候选。
- 不把 `legacy_zero_context_v1` 称为真实空间交互或在线误差反馈。
- 不把 pixel 输出称为米制轨迹。
- 不把三场景/三流门禁称为生产容量或安全认证。
- 不把 `0/60` 人工核验自动填成完成。

## 完整复验顺序

```powershell
py -3.11 -m src.preflight --constraints constraints/research_prototype_py311.txt
py -3.11 scripts/verify_release_assets.py --scope strict
py -3.11 -m unittest discover -s tests -p "test_*.py"
py -3.11 scripts/health_check.py --profile core
py -3.11 scripts/health_check.py --profile full --strict --device auto
py -3.11 scripts/generate_acceptance_report.py
```

随后从干净 HEAD 构建发布包，命令见 `docs/RELEASE.md`。人工核验未完成时最终结论只能是完整研究原型 `ready_with_warnings`。

## 新对话复制提示

```text
请先阅读 D:\i-predictor\docs\HANDOFF.md、docs\STATUS.md、docs\RELEASE.md 和 release\release_profile.yaml。保持研究原型边界，不注册已被拒绝的 idsafe 候选，不读取其 test 做重选，不自动填写 0/60 人工核验。先核对工作树与最新 release_manifest，再从未完成的验证或文档项继续。
```
