# ByteTrack ID-safe 数据与 checkpoint 闭环实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立新的 `public_video_v2_bytetrack_idsafe_v2` 数据、训练候选、checkpoint registry 与正式 M2 证据闭环，同时保留全部历史资产，并从机制上阻止 test 泄漏、跨 run 拼接和 fallback 假阳性。

**Architecture:** 冻结 frames 先派生为只发布一次的 idsafe 数据包与 formal split；训练 candidate 以内容哈希和完整 provenance 形成不可变输入。权威 M2 orchestrator 在一个新的 run 内依次重做 pack comparison、val-only 评估、选择冻结、一次 final test regression、registry/scene/uncertainty/serving/stability/health/acceptance，并让所有 child 直接写入同一 run root。

**Tech Stack:** Python 3.11、PyTorch、NumPy、PyYAML、Ultralytics 8.4.37、lap 0.5.13（最低要求 `lap>=0.5.12`）、`unittest`、YAML、JSON/JSONL、SHA-256、PowerShell。

## Global Constraints

- M2 开始前必须完成 M1 集成并得到干净 tracked worktree；不得把 M1 dirty diff 混入任一 M2 提交或权威 evidence。
- `datasets/motion_samples/public_video_v2`、`public_video_v2_bytetrack`、`run_20260710_201437`、旧 registry profile、旧配置和旧报告均不可原地覆盖。
- candidate 选择只能消费 val、val class/scene slices 和 val matched-retention；selector 不得打开、解析或接收 test 指标。
- split 构建可以物化并哈希 test 资产，但在选择决议冻结前，任何模型、baseline、metric 或 selector 都不得读取 test rows/labels 或产生 test 指标。冻结后仅允许权威 M2 run 做一次 supervised final-test evaluation 并生成最终报告。现有 `mixkit_2026_dark_tunnel`、`mixkit_4442_times_square_sunny` 及使用它们的 serving 场景已经被历史流程观察，只能称为 `regression_not_sealed_holdout`，不得宣称封存 holdout 或独立泛化证据。
- final test regression 可以按预注册门槛阻塞 M2 发布，但不得回写阈值、重选或微调同一 candidate；若 test 反馈导致 candidate 改变，必须冻结新的、从未被训练/评估/serving 使用过的 holdout manifest，旧 test 永久降级为 regression。
- 正式 M2 run 必须包含 pack comparison、formal split audit、完整 idsafe evaluation、selection、registry audit、val scene slices、val uncertainty、final test regression、serving、单流/多流 stability、health 和 acceptance；缺失、skipped、non-finite、hash mismatch 或非零 child exit 都 fail closed。
- 正式 run 的所有 child CLI 都支持成对参数 `--run-id` 与 `--output-root`。formal 模式下 child 只能写 `<output_root>/<run_id>/<component>/`；任一参数缺失、component 已存在或产物落到固定 `latest` 路径都失败。authority parent 以 exclusive create 建立 run root 和 `run_context.json`；staging 的第一个 child 可原子建立同结构 root，后续 child 只能校验并加入同一 context，不能覆盖已有 component。
- `latest.json` 只可在完整 run 成功后原子更新为便利索引，不进入 registry hash，也不能作为 acceptance 输入。
- canonical JSON 统一使用 UTF-8、`sort_keys=True`、`separators=(",", ":")`、`ensure_ascii=False`、`allow_nan=False`；canonical payload 不含时间、run ID、绝对路径或 staging 路径，运行 envelope 单独记录这些字段。
- 所有 pack/split/checkpoint/evaluation/selection 输入通过 SHA-256 与逻辑相对路径闭合。合法但属于另一候选或另一 manifest 的哈希同样视为 lineage mismatch。
- 所有实现、测试、配置和文档 tracked 文件必须先精确提交；权威 evidence 只允许在该提交后的干净 revision 上运行。权威 run 开始后禁止再修改 tracked 文件。
- 公开视频伪标签、proxy 指标、既有 test regression 和自动门禁都不是安全认证；人工 0/60 在 M2 原样披露，但属于 M5 gate。

## File and Evidence Boundaries

- Pack contract and publication: `src/tracking/byte_track.py`, `scripts/build_derived_motion_pack.py`, `configs/public_video_v2_bytetrack_idsafe_v2.yaml`.
- Formal split: `scripts/split_motion_samples.py`, idsafe training config, pack-local `splits/`.
- Lineage and provenance: `src/prediction/idsafe_lineage.py`, `scripts/train_motion_predictor.py`, candidate bundle manifests.
- Selection evidence: `scripts/compare_motion_packs.py`, `scripts/run_idsafe_checkpoint_evaluation.py`, `scripts/select_idsafe_checkpoint.py`.
- Runtime contract: `src/prediction/checkpoint_registry.py`, registry/profile configs, serving/stability runners.
- Same-run evidence: `scripts/run_release_evidence.py`, `scripts/health_check.py`, `scripts/generate_acceptance_report.py`, `outputs/acceptance_runs/<run_id>/`.
- Generated datasets, checkpoints, evidence and access ledgers remain ignored; only source, tests, configs, docs and rebuild recipes are committed.

---

### Task 0: Close M1 and establish a clean baseline

**Files:**
- Audit only: `AGENTS.md`
- Audit only: `README.md`
- Audit only: `configs/README.md`
- Audit only: `configs/serving_regression_public_v2_bytetrack.yaml`
- Audit only: `docs/HANDOFF.md`
- Audit only: `docs/PLANNING.md`
- Audit only: `docs/README.md`
- Audit only: `docs/REQUIREMENTS.md`
- Audit only: `scripts/README.md`
- Audit only: `scripts/health_check.py`
- Audit only: `scripts/run_serving_regression_suite.py`
- Audit only: `src/tracking/byte_track.py`
- Audit only: `tests/test_byte_track.py`
- Audit only: `tests/test_checkpoint_registry.py`
- Audit only: `tests/test_health_check.py`
- Audit only: `tests/test_serving_regression_suite.py`

**Interfaces:**
- Consumes: `docs/superpowers/plans/2026-07-12-multistream-gate-hardening.md` Task 6 and the protected M1 working tree.
- Produces: one committed M1 baseline revision and an empty `git status --porcelain=v1` before any M2 source edit.

- [ ] **Step 1: Confirm this reviewed plan is already a standalone tracked commit**

```powershell
git ls-files --error-unmatch docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md
git diff --exit-code -- docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md
```

Expected: the plan is tracked and unchanged. Plan authoring/review commits this file before an implementation worker starts Task 0; it is not deferred to Task 10.

- [ ] **Step 2: Prove every current dirty path belongs to M1**

Run:

```powershell
git status --short --branch
git diff --check
git diff -- AGENTS.md README.md configs docs scripts src tests
```

Expected: every dirty path maps to the M1 plan; no idsafe data, candidate, registry-v2 or M2 evidence implementation has begun.

- [ ] **Step 3: Complete the M1 plan and its exact-path commit**

Execute M1 Task 6 as written. Do not use `git add .`, `git add -A`, reset, checkout, stash or broad cleanup to manufacture a clean tree.

- [ ] **Step 4: Re-run the M1 baseline gates**

```powershell
py -3.11 -m unittest discover tests
py -3.11 scripts/health_check.py --profile core
py -3.11 scripts/health_check.py --profile full --strict --device auto
```

Expected: all commands exit 0; full strict has no FAIL/SKIP.

- [ ] **Step 5: Enforce the M2 entry gate**

```powershell
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
git rev-parse HEAD
```

Expected: both diffs are empty and porcelain output is empty. If any tracked or untracked non-ignored path remains, stop before Task 1.

---

### Task 1: Expose a complete ByteTrack backend contract

**Files:**
- Modify: `src/tracking/byte_track.py`
- Modify: `scripts/build_derived_motion_pack.py`
- Modify: `tests/test_byte_track.py`
- Modify: `tests/test_build_derived_motion_pack.py`

**Interfaces:**
- Produces: `get_byte_track_contract() -> dict[str, object]` with adapter, Ultralytics, lap and behavior fields consumed by the pack builder and later registry audit.

- [ ] **Step 1: Write failing contract tests**

Require this exact shape for the current formal recipe:

```json
{
  "tracker_type": "byte_track",
  "adapter_version": "ultralytics_instance_scoped_ids_v2",
  "backend_package": "ultralytics",
  "backend_package_version": "8.4.37",
  "assignment_package": "lap",
  "assignment_package_version": "0.5.13",
  "assignment_package_min_version": "0.5.12",
  "byte_track_instance_scoped_ids": true
}
```

Tests must fail when Ultralytics/lap is missing, `lap<0.5.12`, the recipe pins a different exact installed version, adapter behavior is false, or a clip tries to override the pack-level ByteTrack contract.

- [ ] **Step 2: Verify RED**

```powershell
py -3.11 -m unittest tests.test_byte_track tests.test_build_derived_motion_pack -v
```

Expected: new contract tests fail because the structured contract and lap fields do not yet exist.

- [ ] **Step 3: Implement the minimal structured contract**

The adapter owns version discovery and behavior truth. The builder consumes the returned mapping, compares it with `expected_tracker_contract`, and copies the identical mapping into the pack and every clip entry. It must not infer behavior from a class name, log message or recipe boolean.

- [ ] **Step 4: Verify GREEN and commit**

```powershell
py -3.11 -m unittest tests.test_byte_track tests.test_build_derived_motion_pack -v
git add src/tracking/byte_track.py scripts/build_derived_motion_pack.py tests/test_byte_track.py tests/test_build_derived_motion_pack.py
git diff --cached --check
git commit -m "feat: 固化 ByteTrack 派生数据契约"
```

Expected: tests pass; only the four named files are committed.

---

### Task 2: Publish the idsafe pack atomically with logical paths

**Files:**
- Create: `configs/public_video_v2_bytetrack_idsafe_v2.yaml`
- Modify: `configs/README.md`
- Modify: `scripts/build_derived_motion_pack.py`
- Modify: `tests/test_build_derived_motion_pack.py`

**Interfaces:**
- Consumes: Task 1 tracker contract and frozen `datasets/motion_samples/public_video_v2/clips/*/frames.jsonl`.
- Produces: immutable `datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json` schema v2.

- [ ] **Step 1: Add the exact recipe**

```yaml
derived_pack:
  name: public_video_v2_bytetrack_idsafe_v2
  source_pack_config: configs/public_video_v2.yaml
  source_root: datasets/motion_samples/public_video_v2
  output_root: datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2
  tracker_type: byte_track
  expected_tracker_contract:
    adapter_version: ultralytics_instance_scoped_ids_v2
    backend_package: ultralytics
    backend_package_version: 8.4.37
    assignment_package: lap
    assignment_package_version: 0.5.13
    assignment_package_min_version: 0.5.12
    byte_track_instance_scoped_ids: true
```

Copy the historical ByteTrack lifecycle parameters verbatim; do not add per-clip tracker overrides.

- [ ] **Step 2: Write atomic-publication and path tests**

Cover all of the following:

- source, target, any declared historical canonical root, target ancestor/descendant and symlink-equivalent collisions fail before writing;
- non-empty or already-published target fails even when its manifest matches;
- build occurs in a sibling `.<pack-name>.staging-<uuid>` directory and uses same-volume atomic rename;
- failure removes only the newly created staging directory and leaves canonical target absent;
- manifest paths are logical/pack-relative (`clips/<session>/frames.jsonl`, `clips/<session>/motion_samples.jsonl`, `merged_motion_samples.jsonl`);
- manifest contains no drive letter, absolute local root or `.staging-` segment;
- canonical `manifest.json` contains no `generated_at`, run ID or host-specific field; build time, physical staging root and command live in a separate non-canonical `build_envelope.json`;
- source config SHA-256, each frozen frames SHA-256, usage, scene tags, sample SHA-256 and tracker contract survive publication unchanged.

- [ ] **Step 3: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_build_derived_motion_pack -v
py -3.11 scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack_idsafe_v2.yaml --dry-run
```

Expected after implementation: tests pass and dry-run reports the canonical logical root without writing a target directory.

- [ ] **Step 4: Commit tracked implementation before building the real pack**

```powershell
git add configs/public_video_v2_bytetrack_idsafe_v2.yaml configs/README.md scripts/build_derived_motion_pack.py tests/test_build_derived_motion_pack.py
git diff --cached --check
git commit -m "feat: 新增 idsafe-v2 原子派生 recipe"
git status --porcelain=v1 --untracked-files=all
```

Expected: commit succeeds and porcelain is empty; ignored datasets do not appear.

- [ ] **Step 5: Build the immutable pack from the clean revision**

```powershell
py -3.11 scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack_idsafe_v2.yaml
py -3.11 scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack_idsafe_v2.yaml
```

Expected: first command atomically publishes one pack; second command fails with an explicit refusal to overwrite. Do not delete the published pack to make a rerun pass.

---

### Task 3: Make the hashed data manifest authoritative for formal split

**Files:**
- Modify: `scripts/split_motion_samples.py`
- Modify: `tests/test_split_motion_samples.py`
- Create: `configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml`

**Interfaces:**
- Consumes: schema-v2 data manifest and source `configs/public_video_v2.yaml` only as a hash/content cross-check.
- Produces: atomically published pack-local `splits/motion_samples_split_manifest.json` and train/val/test JSONL files.

- [ ] **Step 1: Add formal CLI and failing tests**

Formal command:

```powershell
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest
```

Tests require:

- `--require-versioned-manifest` without both `--data-manifest` and `--pack-config` fails;
- the data manifest's clip `usage` is the sole split authority;
- `source_pack.config_sha256` must equal the current `--pack-config` SHA-256, and the config's session/usage mapping must also equal the hashed manifest mapping;
- a syntactically valid config with a changed role fails rather than reallocating a session;
- `qualitative_only` never enters train, val or test;
- formal split manifest lists every declared session, including zero-row `qualitative_only` sessions, with its authoritative role and input row count;
- train/val/test session sets are pairwise disjoint and val/test each contain car and person;
- when pack `include_qualitative=false`, each qualitative-only session is still declared with `input_row_count=0` and `excluded_row_count=0`, and `train_count + val_count + test_count == merged_sample_count`;
- when pack `include_qualitative=true`, qualitative rows are counted only in `excluded_row_count`, and `train_count + val_count + test_count + excluded_row_count == merged_sample_count`;
- manifest, merged JSONL and every split JSONL SHA-256 are recorded; output paths are pack-relative logical paths;
- split builds in a sibling staging directory, atomically renames to `splits`, removes staging on failure, and refuses any existing target;
- `--verify-existing` performs a read-only hash/usage/count audit of an already published split and cannot rewrite files; with paired `--run-id`/`--output-root` it writes only `<output_root>/<run_id>/formal_split_audit/split_audit.json` plus a run envelope;
- legacy non-formal calls without `--require-versioned-manifest` remain compatible.

- [ ] **Step 2: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_split_motion_samples -v
```

Expected after implementation: all formal and legacy tests pass.

- [ ] **Step 3: Keep the training config blind to test**

The formal training config contains only `train_samples_path`, `val_samples_path`, `split_manifest`, `data_version_manifest` and `pack_config`. It must not contain `test_samples_path`, test metrics or a test threshold. Preserve the historical 6 epochs, seed 42, model contract and `--reinit-schedule` behavior.

- [ ] **Step 4: Commit, then publish the real split once**

```powershell
git add scripts/split_motion_samples.py tests/test_split_motion_samples.py configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml
git diff --cached --check
git commit -m "feat: 固化 idsafe 数据划分契约"
git status --porcelain=v1 --untracked-files=all
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest --verify-existing
```

Expected: tracked worktree is clean before publication; the first split command publishes once, the read-only verify command passes, and another publication attempt without `--verify-existing` refuses overwrite.

---

### Task 4: Compare packs and centralize the idsafe state machine

**Files:**
- Create: `src/prediction/idsafe_lineage.py`
- Create: `scripts/compare_motion_packs.py`
- Create: `tests/test_idsafe_lineage.py`
- Create: `tests/test_compare_motion_packs.py`
- Create: `configs/idsafe_pack_comparison.yaml`

**Interfaces:**
- Produces: canonical `pack_comparison.json`, run envelope and a validated state transition consumed by training, selection and acceptance.

- [ ] **Step 1: Define the only legal M2 states and transitions**

```text
equivalent_unbound_retrain_required -> candidate_trained_selection_required
data_changed_retrain_required      -> candidate_trained_selection_required
candidate_trained_selection_required -> candidate_selected
candidate_trained_selection_required -> candidate_rejected_m2_blocked
candidate_selected -> m2_evidence_complete
candidate_selected -> candidate_release_blocked_after_frozen_test
```

`equivalent_unbound_retrain_required` requires equal merged bytes, all three split bytes and identical session mapping, but an old checkpoint without original input provenance. Any valid data difference produces `data_changed_retrain_required`; equal counts alone never imply equivalence. There is no transition from either final blocked state back to selection within the same test-access cycle.

- [ ] **Step 2: Write failing comparison and state tests**

Comparison covers source config/frames hashes, schema/tracker contract, merged/split hashes, usage/session sets, class/session distribution, short-track ratio, velocity jump, ID-switch proxy and per-clip differences. Source frames drift, session usage drift, duplicate sessions, missing fields or NaN/Infinity fail closed. Same inputs produce identical canonical bytes.

Add paired CLI semantics:

```text
--run-id idsafe_fixture_run --output-root outputs/test_runs
```

Both flags together write only `outputs/test_runs/idsafe_fixture_run/pack_comparison/`; either alone fails.

- [ ] **Step 3: Implement, verify and commit**

```powershell
py -3.11 -m unittest tests.test_idsafe_lineage tests.test_compare_motion_packs -v
git add src/prediction/idsafe_lineage.py scripts/compare_motion_packs.py tests/test_idsafe_lineage.py tests/test_compare_motion_packs.py configs/idsafe_pack_comparison.yaml
git diff --cached --check
git commit -m "test: 增加 idsafe 数据版本差异证据"
```

Expected: canonical payload is deterministic; run envelope records run ID, UTC times, command and current git state separately.

- [ ] **Step 4: Produce the non-authoritative pretraining lineage decision**

```powershell
$pretrainRunId = "idsafe_pretrain_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/compare_motion_packs.py --config configs/idsafe_pack_comparison.yaml --run-id $pretrainRunId --output-root outputs/idsafe_pretraining
```

Expected: comparison writes an immutable canonical payload and then atomically updates `outputs/idsafe_pretraining/pack_comparison_index.json` as a non-authoritative pointer. The decision is exactly one of `equivalent_unbound_retrain_required` or `data_changed_retrain_required`; no test metric is computed.

---

### Task 5: Bind training to complete immutable provenance

**Files:**
- Modify: `scripts/train_motion_predictor.py`
- Modify: `src/prediction/idsafe_lineage.py`
- Create: `tests/test_training_provenance.py`
- Modify: `configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml`

**Interfaces:**
- Produces: immutable `input_provenance.json`, `candidate_bundle_manifest.json`, embedded checkpoint provenance and state `candidate_trained_selection_required`.

- [ ] **Step 1: Write failing provenance tests**

Before any optimizer step, formal training must record and verify:

- `git_revision`, `git_dirty`, sorted dirty paths and `git_dirty_content_sha256`; the dirty hash is over canonical status/path/blob-hash entries and is the SHA-256 of an empty canonical list when clean;
- Python, platform, Torch, CUDA/cuDNN, NumPy, Ultralytics, lap and PyYAML versions;
- complete raw `sys.argv` in order, including `--reinit-schedule`, `--resume-from`, device and output arguments;
- raw config bytes SHA-256 plus canonical effective config and its SHA-256 after CLI overrides, resolved paths, resume semantics and reinitialization schedule are applied;
- data manifest and split manifest SHA-256; exact train/val JSONL hashes, sample counts and session sets; test reference/hash copied from the already-hashed split manifest without opening test bytes;
- tracker/data/model/coordinate contracts;
- resume checkpoint SHA-256 and embedded provenance when present.

Tests monkeypatch test-file opening and require zero test reads. Hash/session mismatch, dirty formal source, missing dependency version, mutated effective config or missing embedded provenance fails before training.

- [ ] **Step 2: Add formal CLI behavior**

Formal training accepts paired `--run-id`/`--output-root`, `--lineage-decision` and `--require-clean-source`. It verifies and pins the Task 4 decision before training, then exclusively creates a sibling staging directory. `input_provenance.json` is written once before optimizer creation and never modified. `best.pt` and `last.pt` embed identical `training_provenance` and `input_provenance_sha256`; after computing the best-checkpoint SHA-256, training derives checkpoint ID with `f"public_v2_bytetrack_idsafe_v2_{best_sha256[:12]}"`, writes the terminal bundle, and atomically publishes the immutable directory under the logical pattern `sha256/{best_sha256}/` below the chosen output root. Existing targets are never overwritten.

- [ ] **Step 3: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_training_provenance -v
```

Expected after implementation: tiny formal training proves the checkpoint, provenance and bundle hashes close; test-open sentinel remains zero.

- [ ] **Step 4: Commit training implementation before the real run**

```powershell
git add scripts/train_motion_predictor.py src/prediction/idsafe_lineage.py tests/test_training_provenance.py configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml
git diff --cached --check
git commit -m "feat: 绑定训练输入与 checkpoint provenance"
git status --porcelain=v1 --untracked-files=all
```

Expected: tracked worktree is clean.

- [ ] **Step 5: Train the content-addressed candidate on the clean revision**

```powershell
$pretrainIndex = Get-Content outputs/idsafe_pretraining/pack_comparison_index.json -Raw | ConvertFrom-Json
$lineageDecision = $pretrainIndex.pack_comparison
$trainRunId = "idsafe_train_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/train_motion_predictor.py --config configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml --reinit-schedule --lineage-decision $lineageDecision --run-id $trainRunId --output-root outputs/idsafe_candidates --require-clean-source
```

Expected: the content-addressed bundle is immutable, preserves the Task 4 retrain reason, transitions to `candidate_trained_selection_required`, and contains no test observation. Atomically update `outputs/idsafe_candidates/candidate_index.json` only after bundle publication; later gates resolve and verify the immutable bundle itself, never trust the pointer.

---

### Task 6: Build val-only selection evaluation and post-freeze test reporting

**Files:**
- Modify: `scripts/run_baseline_comparison.py`
- Modify: `scripts/calibrate_uncertainty_threshold.py`
- Create: `scripts/run_idsafe_checkpoint_evaluation.py`
- Create: `tests/test_idsafe_checkpoint_evaluation.py`
- Create: `configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml`
- Create: `configs/idsafe_checkpoint_evaluation.yaml`

**Interfaces:**
- Produces: canonical `selection_evaluation_manifest.json` from val only and, only after selection freeze, `final_test_regression_report.json`.

- [ ] **Step 1: Make every evaluation child same-run aware**

Add paired `--run-id` and `--output-root` to baseline, uncertainty and idsafe evaluation. Formal mode ignores fixed config output paths and writes component-owned files under the shared run root with exclusive creation. Run envelopes record run ID, component, current git revision, raw command, child start/end/exit and physical output location. Canonical evaluation payloads record only semantic config/source/input hashes, logical paths and metrics; they exclude git revision, dirty state, raw argv, run ID, time and physical root so Task 10 staging and Task 11 authority can reproduce identical bytes after the final tracked config/docs commit.

- [ ] **Step 2: Define a strict two-phase evaluation config**

The config has exactly these roles:

```yaml
partitions:
  selection:
    usage: val
    allowed_evidence: [overall, class_slices, scene_slices, matched_retention]
  final_regression:
    usage: test
    policy: regression_not_sealed_holdout
    requires_frozen_selection: true
```

Historical checkpoint entries use explicit checkpoint IDs and `allow_checkpoint_fallback: false`. Non-authoritative staging receives the exact bundle checkpoint ID through `--expected-checkpoint-id` plus `--no-checkpoint-fallback`; Task 10 writes that same ID into the finalized formal config. Authority requires the config's exact `expected_checkpoint_id` and must equal the verified bundle; no entry may silently fall back.

- [ ] **Step 3: Write RED tests that prove test isolation**

Selection-phase tests must:

- fail if test path, test metric, `overall_test` or a test-tagged slice reaches selector-facing canonical output;
- use a file-open sentinel to prove the real test JSONL is never opened;
- fail on skipped/missing/non-finite, child exit/report mismatch, checkpoint/data/split/input-provenance hash mismatch or sample count drift;
- include KITTI baseline, `target_domain_v1_20260624`, `public_v2_bytetrack_20260710`, the new candidate and constant velocity on the same val bytes;
- report ADE/FDE, velocity L1, point RMSE, car/person val slices and fixed val scene slices.

Scene membership comes only from hashed manifest `scene_tags` and val session IDs. `night`, `low_light` and `crowded` are direct tags; `mixed_traffic` is the fixed derived predicate `pedestrian in scene_tags AND vehicle in scene_tags`, never an evaluator-provided tag. Report `slice_membership_sha256`, `unique_sample_count`, `slice_assignment_count`, `duplicate_assignment_count`, duplicate groups, a symmetric slice-overlap matrix and each sample/session's slice membership. Explicitly disclose that current val `night == low_light` for `mixkit_42039_night_traffic_car_view`, and that `crowded` overlaps derived `mixed_traffic`; these are not independent evidence. Never sum overlapping slice counts as if independent.

Matched-retention uses target retention `0.80`, tolerance `0.01`, the same val samples and deterministic tie handling. Self-calibrated thresholds are disclosed but never used for candidate choice.

- [ ] **Step 4: Define final test access and regression semantics**

`--phase final-test` requires a frozen `candidate_selected` decision whose candidate/evaluation/provenance hashes match the run. Before the evaluation process opens the formal test JSONL, atomically create `outputs/idsafe_test_evaluation_access/<test_split_sha256>.json` with run ID and selection decision hash. Existing ledger means fail without running supervised test evaluation again; prior split construction/hash verification is not counted as a model evaluation.

The one final report uses the historical test sessions only as regression, states that the clips also appear in serving configs, and cannot claim sealed holdout/generalization. It applies the same fixed membership derivation and discloses that test `night == low_light` for `mixkit_2026_dark_tunnel`, while `crowded` overlaps derived `mixed_traffic` for `mixkit_4442_times_square_sunny`; membership hash and overlap matrix remain mandatory. Pre-registered regression gates may produce `candidate_release_blocked_after_frozen_test`; they cannot produce a different selected candidate or threshold. A subsequent candidate cycle requires a new never-observed holdout manifest and split hash.

- [ ] **Step 5: Verify and commit without running the real test**

```powershell
py -3.11 -m unittest tests.test_idsafe_checkpoint_evaluation -v
git add scripts/run_baseline_comparison.py scripts/calibrate_uncertainty_threshold.py scripts/run_idsafe_checkpoint_evaluation.py tests/test_idsafe_checkpoint_evaluation.py configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml configs/idsafe_checkpoint_evaluation.yaml
git diff --cached --check
git commit -m "test: 建立 idsafe checkpoint 分阶段评估证据"
```

Expected: fixture tests cover both phases; no command in this task opens the real idsafe test split.

---

### Task 7: Freeze a unique candidate using val evidence only

**Files:**
- Modify: `src/prediction/idsafe_lineage.py`
- Create: `scripts/select_idsafe_checkpoint.py`
- Create: `tests/test_select_idsafe_checkpoint.py`
- Create: `configs/idsafe_checkpoint_selection.yaml`

**Interfaces:**
- Consumes: same-run canonical pack comparison, candidate bundle and val-only selection evaluation.
- Produces: canonical `selection_decision.json` with `candidate_selected` or `candidate_rejected_m2_blocked`.

- [ ] **Step 1: Encode only predeclared val rules**

The selector applies all of these and no test rule:

1. candidate val FDE is better than constant velocity on the identical val bytes;
2. candidate val FDE is no more than 2% worse than the historical ByteTrack candidate's same-split val FDE;
3. car/person val slices each have at least 20 valid predictions;
4. each predeclared val scene slice (`night`, `low_light`, `crowded`, `mixed_traffic`) has at least 20 valid predictions and no more than 10% FDE regression versus the historical candidate;
5. all outputs are finite and the checkpoint fully loads;
6. at matched retention 0.80±0.01, candidate kept-sample val FDE is no more than 2% worse than the historical candidate;
7. missing/duplicate candidate, fallback, altered slice membership, skipped evidence or hash mismatch rejects M2.

Overlapping scene slices are evaluated individually and disclosed with `slice_membership_sha256`, duplicate groups and the overlap matrix; they are never averaged into an inflated aggregate. Selector recomputes the fixed `mixed_traffic` predicate and membership hash rather than trusting evaluator labels.

- [ ] **Step 2: Bind the decision to lineage**

The selector supports paired `--run-id`/`--output-root` and exclusively owns `<output_root>/<run_id>/selection/`. Canonical decision includes candidate checkpoint ID/SHA-256, `input_provenance_sha256`, candidate bundle SHA-256, pack comparison SHA-256, `evaluation_manifest_sha256`, selection config SHA-256 and selector source SHA-256. It contains no test keys. The run envelope adds `run_id`, UTC times, git revision, raw argv and physical output path but does not alter `selection_decision_sha256`.

- [ ] **Step 3: Write RED tests**

Cover every rule and transition, forged valid 64-hex hashes, a valid evaluation from a different data manifest, a valid provenance from a different checkpoint, test fields injected into otherwise-valid val evidence, duplicate candidates and all non-finite/missing/skipped cases. Selector tests must fail if they attempt to open test.

- [ ] **Step 4: Implement, verify and commit**

```powershell
py -3.11 -m unittest tests.test_idsafe_lineage tests.test_idsafe_checkpoint_evaluation tests.test_select_idsafe_checkpoint -v
git add src/prediction/idsafe_lineage.py scripts/select_idsafe_checkpoint.py tests/test_select_idsafe_checkpoint.py configs/idsafe_checkpoint_selection.yaml
git diff --cached --check
git commit -m "test: 固化 idsafe checkpoint 选择决议"
```

Expected: selection is deterministic and test-blind.

---

### Task 8: Enforce registry lineage and explicit no-fallback runners

**Files:**
- Modify: `configs/checkpoint_registry.yaml`
- Modify: `src/prediction/checkpoint_registry.py`
- Modify: `scripts/audit_checkpoint_registry.py`
- Modify: `scripts/run_serving_regression_suite.py`
- Modify: `scripts/run_stream_stability_test.py`
- Modify: `scripts/run_multistream_stability_test.py`
- Modify: `scripts/health_check.py`
- Modify: `scripts/generate_acceptance_report.py`
- Modify: `tests/test_checkpoint_registry.py`
- Modify: `tests/test_serving_regression_suite.py`
- Modify: `tests/test_stream_stability.py`
- Modify: `tests/test_multistream_stability.py`
- Modify: `tests/test_health_check.py`
- Modify: `tests/test_acceptance_report.py`

**Interfaces:**
- Produces: registry schema support for exact idsafe lineage and same-run formal output overrides. Actual candidate/profile values are finalized in Task 10.

- [ ] **Step 1: Add mandatory registry evidence fields**

An idsafe checkpoint entry must structurally store and verify:

```yaml
evidence_contract:
  input_provenance_sha256: 64-hex
  evaluation_manifest_sha256: 64-hex
  selection_decision_sha256: 64-hex
```

It also pins checkpoint, data manifest, merged samples and split manifest hashes; tracker adapter, Ultralytics and lap contracts; model/data/coordinate contracts; candidate lifecycle; and logical artifact paths. The three required evidence hashes are not free-form metadata.

Audit opens the referenced checkpoint/provenance/evaluation/decision objects, verifies their own SHA-256, then verifies cross-references form one chain. Add legal-but-wrong counterexamples in which every file and 64-hex hash is individually valid but provenance belongs to candidate A, evaluation to manifest B, or decision to candidate C; each must fail `lineage_mismatch`.

- [ ] **Step 2: Require explicit formal profile resolution**

The new profile `bytetrack_public_v2_idsafe_v2` has one primary, no fallback target and explicit `allow_fallback: false`. Every new serving, stream, multistream, health, evaluation and release runner config must contain the exact `expected_checkpoint_id` and `allow_checkpoint_fallback: false`; absent keys are errors, not defaults. Historical profiles/configs remain byte-for-byte unchanged.

- [ ] **Step 3: Make all formal runner outputs same-run scoped**

Add paired `--run-id`/`--output-root` to registry audit, three serving/stability runners, health and acceptance. Formal registry audit writes only:

```text
<output_root>/<run_id>/checkpoint_registry/checkpoint_registry_audit.json
<output_root>/<run_id>/checkpoint_registry/checkpoint_registry_audit.md
```

The three runtime runners verify expected checkpoint ID, no fallback, data/split/merged/provenance/evaluation/decision hashes, tracker/lap contract and pack-relative frames resolution. Serving scenarios using val/test sessions are explicitly labeled regression and cannot be fed back into selection.

- [ ] **Step 4: Add mismatched-lineage RED tests and implement**

```powershell
py -3.11 -m unittest tests.test_checkpoint_registry tests.test_serving_regression_suite tests.test_stream_stability tests.test_multistream_stability tests.test_health_check tests.test_acceptance_report -v
```

Expected after implementation: tampering any hash or substituting a valid artifact from another lineage fails registry, runner, health and acceptance.

- [ ] **Step 5: Commit schema and runner behavior**

```powershell
git add configs/checkpoint_registry.yaml src/prediction/checkpoint_registry.py scripts/audit_checkpoint_registry.py scripts/run_serving_regression_suite.py scripts/run_stream_stability_test.py scripts/run_multistream_stability_test.py scripts/health_check.py scripts/generate_acceptance_report.py tests/test_checkpoint_registry.py tests/test_serving_regression_suite.py tests/test_stream_stability.py tests/test_multistream_stability.py tests/test_health_check.py tests/test_acceptance_report.py
git diff --cached --check
git commit -m "feat: 收紧 idsafe registry 与 runner 契约"
```

Expected: schema implementation is committed; no unresolved candidate placeholder is added.

---

### Task 9: Implement the one-run M2 orchestrator

**Files:**
- Create: `scripts/run_release_evidence.py`
- Create: `tests/test_release_evidence.py`
- Modify: `scripts/health_check.py`
- Modify: `scripts/generate_acceptance_report.py`
- Modify: `tests/test_health_check.py`
- Modify: `tests/test_acceptance_report.py`

**Interfaces:**
- Consumes: release profile plus immutable pack/split/candidate inputs.
- Produces: one exclusive `outputs/acceptance_runs/<run_id>/` with a terminal `run_manifest.json`.

- [ ] **Step 1: Write the required child order**

The orchestrator creates the run root with exclusive semantics and executes sequentially:

1. clean-revision preflight and environment capture, including Python/Torch/NumPy/Ultralytics/lap; record starting HEAD and empty dirty-content hash;
2. pack comparison plus `split_motion_samples.py --verify-existing --run-id $runId --output-root $outputRoot`, producing `formal_split_audit/split_audit.json` from the published split without rewriting it;
3. complete selection-phase idsafe evaluation: baseline, val overall/class/scene and matched-retention uncertainty;
4. val-only selector and frozen selection decision;
5. registry audit against the freshly reproduced evaluation/selection hashes;
6. one final test regression after creating the access ledger;
7. three-scenario serving regression;
8. single-stream stability;
9. multi-stream stability;
10. `health_check --profile full --strict` in consume-current-run mode, running compile/unit/smoke itself and validating rather than re-running steps 5–9;
11. M2 acceptance over the same run;
12. end-of-run check that HEAD equals starting HEAD and the dirty-content hash is still the canonical empty-list hash.

Every child receives the identical `--run-id` and `--output-root`. The parent records full argv, start/end, exit code, stdout/stderr artifact and expected output hash. No child may consume a report whose run ID, current git revision, data hashes or candidate lineage differs.

- [ ] **Step 2: Avoid an acceptance hash cycle**

After steps 1–10, write immutable `evidence_manifest.json` containing all pre-acceptance artifacts. Acceptance verifies it and writes its own report. The orchestrator then writes immutable terminal `run_manifest.json` hashing both the evidence manifest and acceptance report. Never modify `evidence_manifest.json` to append its consumer.

- [ ] **Step 3: Write RED tests**

Cover missing pack comparison, formal split audit, selection evaluation, scene/uncertainty output, selection, registry audit, final test report, serving, either stability report, health or acceptance; mixed run IDs; stale git revision; dirty content; output outside run root; reused run directory; fixed/latest report substitution; child exit 0 with missing report; skipped/non-finite; forged canonical hash; and acceptance returning success for `needs_attention`.

Tests also prove performance children are sequential and health consumes existing same-run reports without rerunning final test or serving/stability.

- [ ] **Step 4: Implement, verify and commit**

```powershell
py -3.11 -m unittest tests.test_release_evidence tests.test_health_check tests.test_acceptance_report -v
git add scripts/run_release_evidence.py tests/test_release_evidence.py scripts/health_check.py scripts/generate_acceptance_report.py tests/test_health_check.py tests/test_acceptance_report.py
git diff --cached --check
git commit -m "feat: 绑定同一 run 的 M2 发布证据"
```

Expected: fixture run proves every required child is same-run and no output is copied in from a fixed diagnostics path.

---

### Task 10: Stage val-only hashes, finalize tracked configs, and commit before authority

**Files:**
- Create: `scripts/finalize_idsafe_release_profile.py`
- Create: `tests/test_finalize_idsafe_release_profile.py`
- Modify: `configs/checkpoint_registry.yaml`
- Modify: `configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml`
- Modify: `configs/idsafe_checkpoint_evaluation.yaml`
- Modify: `configs/idsafe_checkpoint_selection.yaml`
- Create: `configs/serving_regression_public_v2_bytetrack_idsafe_v2.yaml`
- Create: `configs/stream_stability_public_v2_bytetrack_idsafe_v2.yaml`
- Create: `configs/multistream_stability_public_v2_bytetrack_idsafe_v2.yaml`
- Create: `configs/release_profile_idsafe_v2.yaml`
- Modify: `configs/README.md`
- Modify: `README.md`
- Modify: `docs/STATUS.md`
- Modify: `docs/TESTING.md`
- Modify: `docs/CHECKPOINT_MATRIX.md`
- Modify: `docs/HANDOFF.md`

**Interfaces:**
- Consumes: immutable candidate bundle plus non-authoritative, val-only staging evaluation/decision.
- Produces: exact tracked candidate/profile hashes that the authoritative run must reproduce; no test bytes are read.

- [ ] **Step 1: Test the deterministic finalizer**

The finalizer verifies the entire candidate/evaluation/decision chain, refuses any existing idsafe checkpoint/profile entry, and writes exact values into registry and all new runner configs below the explicit `--config-root`. It must not accept a candidate pointer without opening its immutable bundle. It sets `expected_checkpoint_id` everywhere and `allow_checkpoint_fallback: false` everywhere, including baseline/evaluation/selection, serving, stream, multistream and release-profile sections.

```powershell
py -3.11 -m unittest tests.test_finalize_idsafe_release_profile -v
```

Expected after implementation: fixtures show deterministic YAML and reject individually valid but cross-lineage hashes.

- [ ] **Step 2: Run non-authoritative staging selection without test**

```powershell
$candidateIndex = Get-Content outputs/idsafe_candidates/candidate_index.json -Raw | ConvertFrom-Json
$candidateBundle = $candidateIndex.candidate_bundle
$candidateCheckpointId = $candidateIndex.checkpoint_id
$stagingRunId = "idsafe_selection_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/compare_motion_packs.py --config configs/idsafe_pack_comparison.yaml --run-id $stagingRunId --output-root outputs/idsafe_staging
py -3.11 scripts/run_idsafe_checkpoint_evaluation.py --config configs/idsafe_checkpoint_evaluation.yaml --candidate-bundle $candidateBundle --expected-checkpoint-id $candidateCheckpointId --no-checkpoint-fallback --phase selection --run-id $stagingRunId --output-root outputs/idsafe_staging
py -3.11 scripts/select_idsafe_checkpoint.py --config configs/idsafe_checkpoint_selection.yaml --candidate-bundle $candidateBundle --run-id $stagingRunId --output-root outputs/idsafe_staging
```

Expected: staging produces only pack comparison, val evaluation and selection; no test access ledger or test report exists. If selection rejects, M2 remains blocked and no profile is created.

- [ ] **Step 3: Materialize exact registry/profile values from canonical artifacts**

```powershell
$selectionEval = "outputs/idsafe_staging/$stagingRunId/idsafe_evaluation/selection_evaluation_manifest.json"
$selectionDecision = "outputs/idsafe_staging/$stagingRunId/selection/selection_decision.json"
py -3.11 scripts/finalize_idsafe_release_profile.py --candidate-bundle $candidateBundle --selection-evaluation $selectionEval --selection-decision $selectionDecision --registry configs/checkpoint_registry.yaml --config-root configs --release-profile configs/release_profile_idsafe_v2.yaml
```

Expected: new candidate entry stores the exact `input_provenance_sha256`, `evaluation_manifest_sha256` and `selection_decision_sha256`; new profile and every new runner config pin the same checkpoint ID with fallback false. Finalizer writes no outputs or datasets.

- [ ] **Step 4: Update docs before the authoritative run**

Document the exact IDs/hashes now present in the finalized configs, old/new version matrix, val-only selection policy, test regression contamination, one-access rule, overlapping-slice disclosure, pixel-domain/non-safety limitation and the fact that authoritative status comes only from `run_manifest.json`. Do not embed unrun final-test metrics or claim M2 complete.

- [ ] **Step 5: Run all tracked tests and commit every tracked M2 file**

```powershell
py -3.11 -m unittest discover tests
py -3.11 scripts/health_check.py --profile core
git diff --check
git add scripts/finalize_idsafe_release_profile.py tests/test_finalize_idsafe_release_profile.py configs/checkpoint_registry.yaml configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml configs/idsafe_checkpoint_evaluation.yaml configs/idsafe_checkpoint_selection.yaml configs/serving_regression_public_v2_bytetrack_idsafe_v2.yaml configs/stream_stability_public_v2_bytetrack_idsafe_v2.yaml configs/multistream_stability_public_v2_bytetrack_idsafe_v2.yaml configs/release_profile_idsafe_v2.yaml configs/README.md README.md docs/STATUS.md docs/TESTING.md docs/CHECKPOINT_MATRIX.md docs/HANDOFF.md
git diff --cached --check
git commit -m "feat: 完成 idsafe 候选与正式配置闭环"
```

Expected: all tests pass and the exact tracked files are committed. Generated datasets, checkpoints, staging outputs and evidence remain ignored.

- [ ] **Step 6: Prove the authority revision is clean**

```powershell
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
git rev-parse HEAD
```

Expected: porcelain is empty. Any tracked or untracked non-ignored change blocks Task 11; do not run authority and then commit a correction.

---

### Task 11: Run the single authoritative M2 evidence cycle

**Files:**
- Generate only: `outputs/acceptance_runs/<run_id>/`
- Generate only: `outputs/idsafe_test_evaluation_access/<test_split_sha256>.json`
- Modify tracked files: none

**Interfaces:**
- Consumes: the clean Task 10 revision and exact finalized release profile.
- Produces: one same-run evidence manifest, M2 acceptance report and terminal run manifest.

- [ ] **Step 1: Execute the only real final-test access**

```powershell
$runId = "m2_idsafe_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/run_release_evidence.py --release-profile configs/release_profile_idsafe_v2.yaml --profile full --strict --acceptance-scope m2 --device auto --run-id $runId --output-root outputs/acceptance_runs --require-clean-source
```

Expected order is exactly Task 9. The selection decision is frozen before test ledger creation; registry audit is written to `outputs/acceptance_runs/$runId/checkpoint_registry/`, never the legacy global diagnostics path.

- [ ] **Step 2: Inspect the terminal evidence without changing tracked files**

```powershell
$runRoot = "outputs/acceptance_runs/$runId"
Get-Content "$runRoot/evidence_manifest.json" -Raw | ConvertFrom-Json | Select-Object run_id,git_revision,status
Get-Content "$runRoot/acceptance/acceptance_report.json" -Raw | ConvertFrom-Json | Select-Object status,scope
Get-Content "$runRoot/run_manifest.json" -Raw | ConvertFrom-Json | Select-Object run_id,status,evidence_manifest_sha256,acceptance_report_sha256
git status --porcelain=v1 --untracked-files=all
```

Expected: all three run IDs and git revisions agree; every required child is pass with no skip; acceptance scope is `m2`; manual review remains separately disclosed; tracked porcelain remains empty.

- [ ] **Step 3: Apply the no-retune rule**

If final test regression or any post-selection runtime gate fails, retain the frozen decision and mark `candidate_release_blocked_after_frozen_test`. Do not rerun test, edit a threshold, overwrite the run or select another candidate against these sessions. Any candidate change starts a new plan cycle with a new never-observed holdout manifest.

- [ ] **Step 4: Stop with evidence, not a post-evidence commit**

The authoritative `run_manifest.json` is the M2 result. Do not update README, registry, configs or this plan after the run. If a tracked correction is unavoidable, the current authority becomes non-authoritative; because test has already been accessed, a changed candidate requires a new holdout rather than replaying the old test.

---

## Plan Self-Review Checklist

- **No test leakage:** Tasks 3 and 5 keep training blind to test; Tasks 6–7 enforce val-only selection; Task 11 is the first and only real supervised test access after selection freeze.
- **Regression disclosure:** historical test-serving clips are always `regression_not_sealed_holdout`; a test-driven candidate change requires a new holdout.
- **Same-run proof:** Task 9 includes pack comparison, split audit, full idsafe evaluation, selection, registry, scene, uncertainty, serving, both stability gates, health and acceptance; every child receives the same `run_id/output_root`.
- **Immutable lineage:** pack, split and training bundle publish once; canonical evaluation/selection hashes are reproduced in the authoritative run and matched to registry rather than copied from an old manifest.
- **Training provenance:** git revision/dirty content hash, Python/Torch/key dependency versions, raw CLI, raw config hash, canonical effective config and reinit semantics are mandatory.
- **State consistency:** `data_changed_retrain_required` and `equivalent_unbound_retrain_required` feed one explicit state machine with no post-test reselection transition.
- **Registry closure:** `input_provenance_sha256`, `evaluation_manifest_sha256` and `selection_decision_sha256` are structural and cross-validated; valid-but-mismatched counterexamples are tested.
- **No fallback:** new profile and every formal runner config pin one expected checkpoint ID and set fallback false.
- **Atomic logical paths:** staging paths never enter canonical manifests; pack/split publication refuses overwrite and uses pack-relative logical paths.
- **Formal split authority:** hashed data-manifest usage is authoritative; pack config SHA/content is an independent cross-check.
- **Clean authority:** Task 0 requires a clean M1 baseline; Task 10 commits all tracked M2 files; Task 11 runs authority on that clean revision and makes no later tracked commit.
- **Independent audit output:** registry audit is a child artifact inside the M2 run directory.
- **Dependency and slice disclosure:** Ultralytics 8.4.37, lap 0.5.13 / floor 0.5.12, fixed `mixed_traffic` derivation, membership hash, duplicate groups and overlap matrix are explicit.
- **Historical immutability:** old data, configs, profiles, checkpoints and reports are neither modified nor overwritten.
