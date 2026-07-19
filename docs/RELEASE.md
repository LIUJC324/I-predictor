# 研究原型发布流程

## 发布边界

交付物是“可安装、可复现、可审计、可接入、可展示/答辩的完整研究原型发布包”，明确不包含生产级智驾部署或安全认证。

当前默认仍是历史 profile `bytetrack_public_v2` / checkpoint `public_v2_bytetrack_20260710`。新的 idsafe-v2 候选 `public_v2_bytetrack_idsafe_v2_e7054e7e500d` 已按冻结验证集规则被拒绝，未注册、未读取 final test、不得用于正式 serving。

## 构建

必须从干净 revision 执行：

```powershell
$revision = (git rev-parse HEAD).Trim()
$runId = "research_release_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/build_research_release.py `
  --release-profile release/release_profile.yaml `
  --run-id $runId `
  --output-root outputs/releases `
  --expected-git-revision $revision `
  --require-clean-source
```

构建器执行环境 preflight、20 项严格资产校验、`git archive` 源码归档、wheel 构建和允许再分发的证据复制；同时封存最新 full health/acceptance 报告，并生成可直接打开的 `demo/index.html`。最终写入 terminal `release_manifest.json`。所有对象均记录相对路径、size 与 SHA-256；manifest 不自哈希。

复验：

```powershell
py -3.11 scripts/verify_research_release.py `
  --manifest outputs/releases/$runId/release_manifest.json
```

任何缺失、篡改、额外对象、路径逃逸或非 canonical manifest 都失败。

## 证据与限制

- idsafe selection staging：`idsafe_stage_20260716T161128Z`，终态 `candidate_rejected_m2_blocked`。
- 候选通过有限值、类别覆盖、夜间/低光和常速度对比；未通过总体、拥挤/混合交通及 80% 保留集 FDE 门禁。
- candidate selection 未解码 test rows；不存在对 test 的阈值回写或重选。
- 人工核验仍是 `0/60 pending`，发布状态必须保持 warning。
- 默认坐标为像素；合成 homography 只证明接口，不证明真实米制轨迹。
- `legacy_zero_context_v1` 是显式降级契约，不能表述为真实多目标空间交互。
