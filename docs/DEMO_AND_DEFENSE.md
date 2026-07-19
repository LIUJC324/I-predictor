# 展示与答辩说明

## 生成自包含面板

```powershell
$selection = "outputs/idsafe_selection_staging/idsafe_stage_20260716T161128Z/selection/selection_decision.json"
py -3.11 scripts/generate_research_demo.py `
  --selection $selection `
  --output-dir outputs/release_demo/dashboard
```

打开 `outputs/release_demo/dashboard/index.html`。面板直接读取 health、acceptance、候选选择和人工核验 JSON，不把 warning 隐藏成 pass。

正式发布包已预生成同一面板，无需再次运行脚本，直接打开 `<release_run>/demo/index.html`；其输入报告保存在 `<release_run>/audit/` 并受 `release_manifest.json` 的 SHA-256 清单约束。

## 建议 8 分钟叙事

1. 目标（45 秒）：输入连续检测，输出未来像素轨迹、置信诊断与 no-predict。
2. 数据（60 秒）：冻结 frames、tracker 派生、session 划分、manifest 与 SHA-256。
3. 模型（60 秒）：Transformer 融合结构；坦诚说明 legacy 空间/recent-error 为零输入。
4. 服务（90 秒）：每流独立 tracker/lifecycle，共享单模型；同流串行、跨流故障隔离、排空关闭。
5. 评估（75 秒）：ADE/FDE、常速度 baseline、场景切片、uncertainty 与三场景 serving。
6. 负结果（75 秒）：idsafe 候选为何被拒绝，说明固定规则比“挑最好看的指标”更可信。
7. 接入与坐标（45 秒）：标准 JSONL、参考队列、pixel/ground-plane 边界。
8. 限制（45 秒）：0/60 人工核验、公开视频伪标签、非生产/非安全认证。

## 常见追问

- 为什么不发布新候选？它虽优于常速度，但相对历史模型在总体、拥挤/混合交通和保留集上越过预注册上限。
- 是否用了 test 选模型？没有。选择证据声明 `rows_decoded=false`；候选被拒绝后没有申请 final-test grant。
- 输出单位是什么？默认像素。ground-plane 只有绑定真实机位标定后才有物理意义。
- 空间分支是否真的在线工作？模型结构存在，但正式历史权重使用 `legacy_zero_context_v1`；输出会逐条披露。
- 是否可以上车？不可以据此声称。当前是研究原型，没有生产冗余、功能安全、SOTIF 或道路认证。
- 为什么人工核验没完成？人工标签必须由人判断，模型不能代填；因此状态保持 `ready_with_warnings`。
