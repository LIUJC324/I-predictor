# 当前状态

更新时间：2026-07-16

## 直接结论

`i-predictor` 已进入完整研究原型发布工程阶段：M1 多流与门禁真实性闭环完成；M2 建立了新的 idsafe-v2 数据、候选训练和验证集选择证据，但候选按冻结规则被拒绝。默认 serving 继续使用历史 `bytetrack_public_v2`，没有把负结果包装成新版本收益。

发布边界：可安装、可复现、可审计、可接入、可展示/答辩；不包含生产级智驾部署或安全认证。

## 已完成

- Python 3.11 wheel/CLI 元数据、精确直接依赖锁与环境 preflight。
- 20 项外部资产 SHA-256 清单，区分 included、local-only 与 rebuild-only。
- 单模型多流服务、逐流 tracker/lifecycle、真实故障注入、逐流签名、排空关闭与 quiescent 快照。
- ByteTrack 实例级内部 ID、类别隔离和显式 runtime contract。
- idsafe-v2 数据包：14,160 条；train/val/test 为 11,102/1,017/2,041。
- idsafe 候选 checkpoint 与输入 provenance、config lock、val-only evaluation、selection decision、同 run 封存。
- 历史模型逐条输出 `legacy_zero_context_v1` 降级披露。
- 版本化 synthetic homography 样例、四点映射、可逆性和退化检查。
- 上游单 worker 参考队列 adapter：Future 异常、reset/remove 顺序、重试与排空关闭。
- 自包含答辩 HTML 与内容寻址研究发布包构建/复验脚本。

## M2 结论

候选 `public_v2_bytetrack_idsafe_v2_e7054e7e500d`：

- 通过：有限值/完整性、优于常速度、car/person 样本数、夜间/低光切片、保留率。
- 未通过：总体 FDE 比历史模型上限、拥挤与混合交通切片、80% 保留集 FDE。
- 终态：`candidate_rejected_m2_blocked`。
- test：未解码；没有 final-test grant、重选或阈值放宽。

封存 run：`outputs/idsafe_selection_staging/idsafe_stage_20260716T161128Z/`。

## 仍保留的 warning

1. 人工核验 `0/60 pending`，不能由自动化或模型代填。
2. 默认 checkpoint 的空间上下文和 recent error 为显式 legacy 零输入，尚无真实特征闭环。
3. 默认输出为像素轨迹；synthetic homography 不是实机标定。
4. 视频伪标签与 proxy 指标不等于人工真值或道路安全指标。
5. 三流稳定性是固定研究门禁，不是生产容量承诺。
6. 仓库尚未声明公共开源许可证，对外分发须单独审查。

## 权威入口

- 安装：`docs/INSTALLATION.md`
- 资产/构建：`docs/RELEASE.md`
- 接入：`docs/INTEGRATION.md`
- 展示答辩：`docs/DEMO_AND_DEFENSE.md`
- 发布配置：`release/release_profile.yaml`
- 资产清单：`release/asset_manifest.yaml`
