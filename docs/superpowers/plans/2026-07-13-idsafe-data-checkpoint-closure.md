# ByteTrack ID-safe 数据与 checkpoint 闭环实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立新的 `public_video_v2_bytetrack_idsafe_v2` 数据、训练候选、checkpoint registry 与正式 M2 证据闭环，同时保留全部历史资产，并从机制上阻止 test 泄漏、跨 run 拼接和 fallback 假阳性。

**Architecture:** 冻结 frames 先派生为只发布一次的 idsafe 数据包与 formal split；训练 candidate 以内容哈希和完整 provenance 形成不可变输入。内容寻址 candidate 先物化并提交最终 candidate-bound selection/evaluation configs，staging 与 authority 随后消费相同字节和 config SHA。权威 M2 orchestrator 在一个新的 run 内生成全 pack 数据审计及独立 val-only selection view，再完成 val-only 评估/选择、一次 final test regression、registry/serving/stability/health/acceptance；formal child 只写同一 run root，只有 parent control-plane 能发布明确白名单内的全局记录。

**Tech Stack:** Python 3.11、PyTorch、NumPy、PyYAML、Ultralytics 8.4.37、lap 0.5.13（最低要求 `lap>=0.5.12`）、`unittest`、YAML、JSON/JSONL、SHA-256、PowerShell。

## Global Constraints

- M2 开始前必须验证 `67297da` 与 `65c7a64` 都是当前 HEAD 的祖先、固定 M1 report/review 哈希未漂移、M1 executable/config/test paths 自 `67297da` 未变且工作树干净；不得重做、重提或覆盖已经完成的 M1 Task 6。
- `datasets/motion_samples/public_video_v2`、`public_video_v2_bytetrack`、`run_20260710_201437`、旧 registry profile、旧配置和旧报告均不可原地覆盖。
- candidate 选择只能消费独立 canonical `selection_pack_view.json`、val、val class/scene slices 和 val matched-retention。该 view 只有 val/val slices 与 lineage 哈希并有独立 SHA-256；selector 不得打开、解析或接收物理 full-pack comparison、test 字段、per-clip test metric 或 test-tagged evidence。
- split 构建和 pre-selection pack audit 可以物化 test 资产并记录 logical path、byte SHA-256、size、manifest-authoritative row count、usage，以及对象记录 key/type 与 declared schema 完整性；这里的 schema 完整性不是 test row-level JSON/schema validation。选择决议冻结前，任何模型、baseline、metric、quality statistic 或 selector 都不得读取/解析 test rows/labels，或产生 class distribution、short-track、velocity-jump、ID-switch、per-clip numeric difference 等 test 派生统计。冻结后仅允许权威 M2 run 在父进程一次性 grant 下启动一个 final-test child；该 child 首次读取 test rows 后同时生成 test 数据质量审计与 supervised final-test regression，二者共享同一已消费 ledger。现有 `mixkit_2026_dark_tunnel`、`mixkit_4442_times_square_sunny` 及使用它们的 serving 场景已经被历史流程观察，只能称为 `regression_not_sealed_holdout`，不得宣称封存 holdout 或独立泛化证据。
- final test regression 可以按预注册门槛阻塞 M2 发布，但不得回写阈值、重选或微调同一 candidate；若 test 反馈导致 candidate 改变，必须冻结新的、从未被训练/评估/serving 使用过的 holdout manifest，旧 test 永久降级为 regression。
- 正式 M2 run 必须包含 pre-selection structural pack comparison、formal split audit、完整 idsafe evaluation、selection、registry audit、val scene slices、val uncertainty、一次性 final-test data audit 与 regression、serving、单流/多流 stability、health 和 acceptance；缺失、skipped、non-finite、hash mismatch 或非零 child exit 都 fail closed。
- 正式 run 的所有 child CLI 都支持成对参数 `--run-id` 与 `--output-root`。formal 模式下 child 只能写 `<output_root>/<run_id>/<component>/`；任一参数缺失、component 已存在或任何 child 尝试写 run root 外路径、固定 diagnostics 或 `latest` 都失败。authority parent 以 exclusive create 建立 run root 和 `run_context.json`；staging 的第一个 child 可原子建立同结构 root，后续 child 只能校验并加入同一 context，不能覆盖已有 component。
- run-root 外写入只有显式 parent control-plane 例外：comparison child 成功后所属 top-level parent 可发布 `outputs/idsafe_pretraining/pack_comparison_index.json`；training child 成功后所属 parent 可先发布内容寻址 `outputs/idsafe_candidates/sha256/<candidate_bundle_sha256>/`，再更新 `outputs/idsafe_candidates/candidate_index.json`；authority parent 可发布 `outputs/idsafe_test_evaluation_access/<test_split_sha256>.json`。publisher 必须持 per-key 跨进程锁、校验规范化目标严格命中白名单并用同卷临时文件/目录加原子 rename；comparison/candidate bundle/index 相同 canonical bytes 是幂等 no-op、不同 bytes fail closed。test ledger 是显式非幂等例外：parent 在启动 final-test child 前持锁 exclusive-create `reserved` 记录，任何已存在记录（即使字节相同）都以 `test_already_accessed` 拒绝第二次访问；child 完成后 parent 在不释放锁的情况下原子写 terminal 状态，child 从不写全局 ledger。
- M2 authority 不创建或更新 `latest.json`；任何历史 `latest` 只能作人工便利索引，不进入 registry hash，也不能作为 acceptance 输入。
- canonical JSON 文件统一为 UTF-8 without BOM、LF、`sort_keys=True`、`separators=(",", ":")`、`ensure_ascii=False`、`allow_nan=False`，并以一个 LF 结尾；canonical JSONL 将每个同规则对象编码为一行并以 LF 结尾。语义无序数组必须先按预声明稳定键排序（对象清单按 logical POSIX path，session/clip 按 session ID，sample 按 session/frame/track ID），不得依赖目录遍历、dict insertion 或平台顺序。canonical payload 不含时间、run ID、绝对/physical/staging 路径；运行 envelope 单独记录这些字段。
- canonical payload 禁止自嵌其自身文件/目录 SHA。`selection_pack_view.json` 不含 `selection_pack_view_sha256`，其落盘文件 digest 由外部 comparison control record 与后续 lineage decision 引用。candidate bundle manifest 不含 `candidate_bundle_sha256`；外部 sealed envelope 对固定对象集合及排除 self-hash 的 canonical manifest payload 计算 bundle digest，内容寻址目录名、candidate index 与 registry 只引用该外部 digest。所有 tests 必须证明 digest 可从已落盘 bytes 重算且任一 preimage 对象篡改会失败。
- 所有 pack/split/checkpoint/evaluation/selection 输入通过 SHA-256 与逻辑相对路径闭合。合法但属于另一候选或另一 manifest 的哈希同样视为 lineage mismatch。
- candidate bundle 必须先生成最终 baseline/evaluation/selection config bytes，三份 tracked config 及其 config-lock 在任何 staging evidence 前提交。staging 与 authority 必须记录并比较相同 raw/effective config SHA-256；任何 finalizer 都不得修改已进入 config-lock 或 evidence hash 的配置。
- M2 精确复现约束位于 `constraints/idsafe_v2.txt`，在 CPython 3.11 下通过 `requirements.txt -c constraints/idsafe_v2.txt` 安装并精确锁定 `ultralytics==8.4.37`、`lap==0.5.13`。历史 `requirements.txt` 继续保留兼容 floor；M7 才负责完整 transitive lock。
- 所有实现、测试、配置和文档 tracked 文件必须先精确提交；权威 evidence 只允许在该提交后的干净 revision 上运行。权威 run 开始后禁止再修改 tracked 文件。
- 公开视频伪标签、proxy 指标、既有 test regression 和自动门禁都不是安全认证；人工 0/60 在 M2 原样披露，但属于 M5 gate。

## File and Evidence Boundaries

- Pack contract and publication: `src/tracking/byte_track.py`, `scripts/build_derived_motion_pack.py`, `configs/public_video_v2_bytetrack_idsafe_v2.yaml`.
- Formal split: `scripts/split_motion_samples.py`, idsafe training config, pack-local `splits/`.
- Lineage and provenance: `src/prediction/idsafe_lineage.py`, `scripts/train_motion_predictor.py`, candidate bundle manifests.
- Selection evidence: full-pack `scripts/compare_motion_packs.py` data audit, its independent val-only `selection_pack_view.json`, `scripts/run_idsafe_checkpoint_evaluation.py`, `scripts/select_idsafe_checkpoint.py` and byte-stable candidate config lock.
- Runtime contract: `src/prediction/checkpoint_registry.py`, registry/profile configs, serving/stability runners.
- Same-run evidence: `scripts/run_release_evidence.py`, `scripts/health_check.py`, `scripts/generate_acceptance_report.py`, `outputs/acceptance_runs/<run_id>/`.
- Parent-only control plane: `src/prediction/idsafe_control_plane.py`; no child CLI receives an arbitrary external output path.
- Generated datasets, checkpoints, evidence and access ledgers remain ignored; only source, tests, configs, docs and rebuild recipes are committed.

---

### Task 0: Verify the already-completed M1 authority and establish a clean entry

**Files:**
- Audit only: commit `67297da3e090d3f73b726214542d3689ec88237f`
- Audit only: commit `65c7a64c0317f9e94b368c7c5b865a417417ed50`
- Audit only: `.superpowers/sdd/m1-task6-report.md`
- Audit only: `.superpowers/sdd/review-40e580b..67297da.diff`
- Audit only: M1 executable/config/test paths listed below

**Interfaces:**
- Consumes: already-committed M1 authority `67297da`, its reviewed documentation refresh `65c7a64`, and immutable ignored review records.
- Produces: verified ancestry, unchanged M1 runtime surface, fresh non-overwriting static/unit evidence and empty porcelain before any M2 source edit; produces no commit.

- [ ] **Step 1: Confirm this reviewed plan is already a standalone tracked commit**

```powershell
git ls-files --error-unmatch docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md
git diff --exit-code -- docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md
```

Expected: the plan is tracked and unchanged. Plan authoring/review commits this file before an implementation worker starts Task 0; it is not deferred to Task 10.

- [ ] **Step 2: Verify both required commits are ancestors**

```powershell
$requiredAncestors = @(
    "67297da3e090d3f73b726214542d3689ec88237f",
    "65c7a64c0317f9e94b368c7c5b865a417417ed50"
)
foreach ($commit in $requiredAncestors) {
    git merge-base --is-ancestor $commit HEAD
    if ($LASTEXITCODE -ne 0) { throw "$commit is not an ancestor of HEAD" }
}
```

Expected: both checks exit 0. Do not cherry-pick, amend or recommit M1.

- [ ] **Step 3: Verify the fixed M1 report and review bytes**

```powershell
$expectedEvidence = @{
    ".superpowers/sdd/m1-task6-report.md" = "c9156791856a5eeb70eb93be104ea342897edd9ddda284dad6e4200dc3005f99"
    ".superpowers/sdd/review-40e580b..67297da.diff" = "5f5148c80348e46ae6f42e93e9500ddef7c1599a484f360147862bec2f978d6b"
}
foreach ($entry in $expectedEvidence.GetEnumerator()) {
    if (-not (Test-Path -LiteralPath $entry.Key)) { throw "missing M1 evidence: $($entry.Key)" }
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $entry.Key).Hash.ToLowerInvariant()
    if ($actual -ne $entry.Value) { throw "M1 evidence hash mismatch: $($entry.Key)" }
}
```

Expected: both ignored historical evidence objects match exactly; never regenerate or overwrite them.

- [ ] **Step 4: Prove M1 executable/config/test paths have not changed since `67297da`**

```powershell
$m1RuntimePaths = @(
    "configs/serving_regression_public_v2_bytetrack.yaml",
    "scripts/health_check.py",
    "scripts/run_serving_regression_suite.py",
    "src/tracking/byte_track.py",
    "tests/test_byte_track.py",
    "tests/test_checkpoint_registry.py",
    "tests/test_health_check.py",
    "tests/test_serving_regression_suite.py"
)
git diff --exit-code 67297da3e090d3f73b726214542d3689ec88237f..HEAD -- $m1RuntimePaths
```

Expected: no diff. `65c7a64` may refresh documentation only; it must not change these runtime paths.

- [ ] **Step 5: Run only non-overwriting verification and enforce the M2 entry gate**

```powershell
py -3.11 -m unittest discover tests
git diff --check
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
git rev-parse HEAD
```

Expected: the existing suite reports exactly `Ran 158 tests` and `OK`; both diffs and porcelain are empty. Reuse the fresh fixed M1 authority recorded above and do **not** run `health_check --profile full` or performance runners here because they overwrite fixed diagnostics. Task 0 has no `git commit`, so an already-completed M1 can never fall into a `nothing to commit` failure; Task 9 adds a RED preflight fixture that enforces this behavior.

---

### Task 1: Expose a complete ByteTrack backend contract

**Files:**
- Audit only: `requirements.txt`
- Create: `constraints/idsafe_v2.txt`
- Modify: `src/tracking/byte_track.py`
- Modify: `scripts/build_derived_motion_pack.py`
- Modify: `tests/test_byte_track.py`
- Modify: `tests/test_build_derived_motion_pack.py`

**Interfaces:**
- Produces: `get_byte_track_contract() -> dict[str, object]` with Python, adapter, Ultralytics, lap and behavior fields consumed by the pack builder and later registry audit; exact direct pins live in `constraints/idsafe_v2.txt`.

- [ ] **Step 1: Write failing contract tests**

Require this exact shape for the current formal recipe:

```json
{
  "python_version": "3.11",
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

Create this narrow M2 constraint file without changing historical floors in `requirements.txt`:

```text
# idsafe-v2 formal runtime: CPython 3.11
ultralytics==8.4.37
lap==0.5.13
```

Formal exact validation is enabled only when a recipe contains `expected_tracker_contract`; the new idsafe-v2 recipe requires it, while historical recipes without that key retain their existing behavior unchanged. The validator first requires `set(actual.keys()) == set(expected.keys())`, then for every key requires both `type(actual[key]) is type(expected[key])` and exact value equality. It must not use coercion, subset matching or Python's loose `True == 1` behavior.

Tests must fail when formal mode is not Python 3.11, Ultralytics/lap is missing, `lap<0.5.12`, either exact constraint pin differs from the installed/backend/data contract, key sets differ, a field has equal-looking value with a different exact type, adapter behavior is false, or a clip contains any tracker/lifecycle override even when the repeated value equals the pack-level value. Per-clip `tracker_type`, tracker parameter maps and lifecycle fields are forbidden as structural keys rather than merged. `test_idsafe_constraints_match_tracker_contract` parses the constraints rather than duplicating constants only in the assertion; legacy fixtures prove recipes without `expected_tracker_contract` remain byte/behavior compatible.

- [ ] **Step 2: Verify RED**

```powershell
py -3.11 -m pip install -r requirements.txt -c constraints/idsafe_v2.txt
py -3.11 -m unittest tests.test_byte_track tests.test_build_derived_motion_pack -v
```

Expected: new contract tests fail because the structured contract and lap fields do not yet exist.

- [ ] **Step 3: Implement the minimal structured contract**

The adapter owns version discovery and behavior truth. The builder consumes the returned mapping, performs the exact key-set/type/value comparison above when `expected_tracker_contract` exists, and copies the identical actual mapping into the pack and every clip entry. It must not infer behavior from a class name, log message or recipe boolean, coerce types, silently ignore extra keys or merge per-clip tracker/lifecycle fields.

- [ ] **Step 4: Verify GREEN and commit**

```powershell
py -3.11 -m unittest tests.test_byte_track tests.test_build_derived_motion_pack -v
git add constraints/idsafe_v2.txt src/tracking/byte_track.py scripts/build_derived_motion_pack.py tests/test_byte_track.py tests/test_build_derived_motion_pack.py
git diff --cached --check
git commit -m "feat: 固化 ByteTrack 派生数据契约"
```

Expected: tests pass; only the five named files are committed. This is a direct idsafe-v2 compatibility constraint, not the complete transitive lock deferred to M7.

---

### Task 2: Publish the idsafe pack atomically with logical paths

**Files:**
- Create: `configs/public_video_v2_bytetrack_idsafe_v2.yaml`
- Modify: `configs/README.md`
- Modify: `scripts/build_derived_motion_pack.py`
- Modify: `tests/test_build_derived_motion_pack.py`

**Interfaces:**
- Consumes: Task 1 tracker contract and one unified immutable input snapshot of every raw frozen `datasets/motion_samples/public_video_v2/clips/<session_id>/frames.jsonl` byte stream.
- Produces: immutable `datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json` schema v2. Every clip exposes the complete producer interface `source_frames = {logical_path, sha256, size_bytes, row_count, schema}` for the raw frozen source snapshot, in addition to the distinct canonical rewritten `frames` object.

- [ ] **Step 1: Add the exact recipe**

```yaml
derived_pack:
  name: public_video_v2_bytetrack_idsafe_v2
  manifest_schema_version: 2
  logical_root: public_video_v2_bytetrack_idsafe_v2
  source_pack_config: configs/public_video_v2.yaml
  source_root: datasets/motion_samples/public_video_v2
  canonical_target: datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2
  historical_canonical_roots:
    - datasets/motion_samples/public_video_v2
    - datasets/motion_samples/public_video_v2_bytetrack
  tracker_type: byte_track
  expected_tracker_contract:
    tracker_type: byte_track
    python_version: "3.11"
    adapter_version: ultralytics_instance_scoped_ids_v2
    backend_package: ultralytics
    backend_package_version: 8.4.37
    assignment_package: lap
    assignment_package_version: 0.5.13
    assignment_package_min_version: 0.5.12
    byte_track_instance_scoped_ids: true
```

`expected_tracker_contract` is compared as the complete exact mapping returned by Task 1, so its nested `tracker_type: byte_track` is mandatory even though the recipe also has a top-level dispatch key. Copy the historical ByteTrack lifecycle parameters verbatim; do not add per-clip tracker overrides.

- [ ] **Step 2: Write atomic-publication and path tests**

Cover these grouped invariants without changing historical pack bytes or recipes:

- **Preflight and mode separation:** formal CLI has one mutually exclusive mode: default build, `--dry-run`, or `--verify-existing`; `--dry-run`/`--verify-existing` cannot be combined. Build and dry-run both resolve `source_root`, `canonical_target`, every `historical_canonical_root`, symlink/junction equivalence and ancestor/descendant collisions before tracker construction or any write. An existing canonical target always fails build and dry-run even when bytes match. UNC targets, cross-volume staging assumptions and an unresolvable/non-local parent fail explicitly before tracker execution.
- **Read-only verification:** `--verify-existing` requires an existing schema-v2 target and audits manifest/file SHA-256, logical paths, row/count/session/usage invariants and exact tracker contract. For each `clips[].source_frames`, it snapshots the current raw file under the verified source-pack authority, recomputes raw SHA-256/size, parses the exact same snapshot bytes under the declared frame-JSONL schema to reproduce row count/schema, compares all five fields, and performs a terminal rehash to close source drift. It never resolves `source_frames.logical_path` against the idsafe target, substitutes canonical `clips[].frames`, constructs/calls tracker, creates staging, rewrites envelope/index, changes any file or directory mtime, or treats a missing target as build permission.
- **Path model:** `logical_root` is a portable identity, while `canonical_target` is the resolved physical publication directory. Every manifest/envelope object path is created with `PurePosixPath` and remains pack-relative (`clips/<session>/frames.jsonl`, `clips/<session>/motion_samples.jsonl`, `clips/<session>/track_diagnostics.json`, `merged_motion_samples.jsonl`). `clips[].source_frames.logical_path` is exactly `clips/<session_id>/frames.jsonl` and is scoped to the verified raw source-pack authority; `clips[].frames.logical_path` may carry the same relative token but is scoped to the idsafe target and names canonical rewritten bytes. Consumers must select the declared field/authority rather than resolve the path token alone. Canonical payloads and nested `diagnostics`/`track_diagnostics` are recursively rejected if they contain a drive letter, absolute/UNC path, physical source/target, staging name or host-specific separator.
- **Raw-source lineage interface:** capture each frozen frame file once as unified input-snapshot bytes before derivation. Populate `clips[].source_frames.sha256` and `size_bytes` directly from those exact raw bytes; obtain `row_count` and `schema` only by exact frame-JSONL schema reading of the same snapshot bytes, without canonical rewrite before hashing. The record has exactly `{logical_path, sha256, size_bytes, row_count, schema}`. Separately parse and canonically rewrite that snapshot into `clips[].frames`; its bytes/hash/size may differ, so equality between `source_frames` and `frames` is neither required nor assumed.
- **Canonical bytes and hashes:** manifest/diagnostics JSON and canonical frames/samples/merged JSONL obey the global UTF-8-no-BOM/LF/canonical-object rules and stable clip/sample ordering. Every clip records the distinct raw `source_frames` record plus canonical frames, motion-samples and track-diagnostics SHA-256/size/row counts; pack records merged JSONL, source config, usage, scene tags and exact tracker contract. `manifest.json` contains no manifest-file SHA, `generated_at`, run ID or host field; its file SHA is written only to `build_envelope.json` and later lineage objects, avoiding self-hash.
- **Owned staging and Windows publication:** staging is a newly exclusive-created sibling `.<target-leaf>.staging-<uuid>` under `canonical_target.parent`, carries an ownership marker/nonce and is therefore same-volume. Failure removes only the staging directory whose marker matches this invocation; it never deletes canonical target, source, historical roots or another staging directory. Immediately before publication, rehash frozen source/config inputs and recheck target absence to catch source drift/target race. Publish on Windows only with `os.rename(staging, canonical_target)` to a still-nonexistent target; do not use `shutil.move`, `os.replace`, cross-volume fallback or an UNC atomicity assumption.
- **Race/compatibility tests:** cover target appearing between preflight and rename, raw source bytes changing after the unified snapshot but before terminal rehash/rename, symlink/junction/ancestor collisions, owned-versus-foreign staging cleanup, canonical bytes independent of traversal order, recursive path scrubbing, exact manifest schema/version and historical configs/packs remaining byte-for-byte immutable. A non-canonical raw-frame fixture proves `source_frames` preserves raw SHA-256/size while `frames` contains different canonical rewritten bytes; replacing the source record with the otherwise-valid canonical `frames` record must fail both build validation and `--verify-existing`.

- [ ] **Step 3: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_build_derived_motion_pack -v
py -3.11 scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack_idsafe_v2.yaml --dry-run
```

Expected after implementation: tests pass and, only while the canonical target is absent, dry-run reports logical root/canonical target/sibling staging plan without constructing tracker or writing anything. Tests prove every `source_frames` field comes from one raw input snapshot, exact-schema row reading uses those same bytes, canonical `frames` substitution fails, and terminal source-snapshot drift is caught. A fixture with an existing target proves dry-run fails before tracker/staging.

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
py -3.11 scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack_idsafe_v2.yaml --verify-existing
```

Expected: first command atomically publishes one pack only after terminal raw-source snapshot rehash proves every `source_frames` record still matches current frozen bytes; second default-build command fails with an explicit refusal to overwrite; third command succeeds only after independently reproducing all five `source_frames` fields from current raw source snapshot bytes and a terminal drift check, with identical before/after file and directory mtimes and zero tracker calls. Canonical `clips[].frames` substitution fails verification. Do not delete the published pack to make a rerun pass.

---

### Task 3: Make the hashed data manifest authoritative for formal split

**Files:**
- Modify: `scripts/split_motion_samples.py`
- Create: `tests/test_split_motion_samples.py`
- Create: `configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml`

**Interfaces:**
- Consumes: pack-local `build_envelope.json` as the cross-file authority for the current schema-v2 `manifest.json`. The envelope's exact five-key `manifest` record authenticates the bounded canonical manifest bytes; only that authenticated manifest's `clips[].usage` and `clips[].motion_samples` declarations allocate formal splits. Source `configs/public_video_v2.yaml` is only a hash/content cross-check, while `--input` is only the declared merged-object logical-path/hash/size cross-check and is never a row-allocation source. Task 3 implements a split-specific structural consumer and must not call or reuse `build_derived_motion_pack.py`'s formal verifier because that verifier reads test rows.
- Produces: atomically published pack-local `splits/motion_samples_split_manifest.json` and deterministic train/val/test JSONL files under the exact safe schema frozen below. The split manifest copies the authenticated envelope `manifest` record unchanged into `data_manifest`. The test output is a fixed-order binary concatenation of manifest-declared per-clip objects, and its row count is inherited rather than observed from physical bytes. Read-only verification can additionally emit an exact-schema `formal_split_audit` payload plus a separate runtime envelope; runtime identity/timing/path fields never enter the canonical split or audit payload.

- [ ] **Step 1: Add formal CLI and failing tests**

Formal command:

```powershell
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest
```

Tests require:

- `--require-versioned-manifest` without both `--data-manifest` and `--pack-config` fails;
- argument parsing branches into a dedicated formal path before legacy `read_rows()`, `summarize()`, row-based session allocation or any other JSONL row reader is called; legacy helpers are unreachable in formal mode;
- before staging, opening any motion-sample object or calling any builder verifier, formal build and `--verify-existing` require `--data-manifest` to name pack-root `manifest.json`, then read its sibling pack-local `build_envelope.json` and the manifest with fixed positive byte bounds into one immutable snapshot. Both files must be canonical JSON; the envelope has exact top-level keys `{logical_root, manifest, schema_version, staging_ownership}`, `schema_version` is exact non-boolean integer `1`, `logical_root` equals both the manifest `logical_root` and expected pack logical root, and `staging_ownership` is exactly `{nonce}` with a 32-character lowercase hexadecimal string;
- envelope `manifest` is exactly `{logical_path, sha256, size_bytes, row_count, schema}` with `logical_path="manifest.json"`, lowercase-hex 64-character `sha256`, exact non-boolean nonnegative integer `size_bytes`, exact non-boolean integer `row_count=1`, and `schema="idsafe_motion_pack_manifest_v2"`. Its SHA-256 and size are recomputed from the same bounded canonical manifest snapshot bytes before parsing that manifest. Missing/extra keys, strings or booleans coerced to integers, wrong versions/schemas, logical-root mismatch, envelope/manifest tampering and non-canonical encodings all fail closed before staging;
- immediately before build publication, or before verification success/audit emission, re-read and rehash both `build_envelope.json` and `manifest.json` and require exact equality with the unified snapshot. A terminal envelope or manifest drift failure removes only owned staging and leaves zero staging directories and no published/audit output;
- the data manifest's exact schema-v2 `clips[].usage` and self-describing `clips[].motion_samples = {logical_path, sha256, size_bytes, row_count, schema}` declarations are the sole split authority; logical paths must remain beneath the pack root and exact key/type checks reject coercions, extras, symlinks/reparse points and path escapes;
- schema-v2 `source_pack.config.sha256` must equal the current `--pack-config` SHA-256, and the config's session/usage mapping must also equal the hashed manifest mapping;
- `source_pack.config.logical_path` is Task 2's authenticated portable `PROJECT_ROOT`-relative input identity, currently exactly `configs/public_video_v2.yaml`: resolve that identity only beneath `PROJECT_ROOT`, require its resolved path to equal the explicit `--pack-config` resolved path, and verify SHA-256/size from one bounded raw-byte snapshot before parsing its session/usage mapping. Never resolve this input identity beneath the pack root;
- a syntactically valid config with a changed role fails rather than reallocating a session;
- formal output order is the canonical data-manifest clip order. A dedicated opaque helper opens each test source and destination only in binary mode, repeatedly calls `read(chunk_size)` with a fixed positive bound, hashes and copies exactly those bytes, and supports neither text mode nor unbounded reads;
- test paths fail on text open, `read()` without a positive bound, iteration, `readline`, `splitlines`, decode, `json.loads`, sample/session/class deserialization or physical newline counting. Formal test handling validates only the declared object schema/key/type contract, never row-level JSON;
- test count authority flows only as `data manifest clips[].motion_samples.row_count -> sum(test clips) -> split manifest outputs.test.row_count -> later comparison/audit`; no code may derive or repair it from test bytes;
- `qualitative_only` never enters train, val or test;
- formal split manifest lists every declared session, including zero-row `qualitative_only` sessions, with its authoritative role and input row count;
- train/val/test session sets are pairwise disjoint. Val car/person coverage is deferred to Task 6 evaluation and Task 7 selection gates; test class coverage is available only to the granted final-test child;
- when pack `include_qualitative=false`, each qualitative-only session is still declared with `input_row_count=0` and `excluded_row_count=0`, its row object is not opened, and `train_count + val_count + test_count == merged_samples.row_count` using only manifest-declared counts;
- when pack `include_qualitative=true`, qualitative rows are counted only in `excluded_row_count`, and `train_count + val_count + test_count + excluded_row_count == merged_samples.row_count`, again without counting physical rows;
- manifest, merged JSONL and every split JSONL SHA-256/size are recorded; output paths are pack-relative logical paths. The formal split manifest exposes for test only logical path, SHA-256, size, inherited row count, usage and declared schema, with no `summary.test`, class/history/future distribution or other test-derived field;
- split builds in a sibling staging directory, atomically renames to `splits`, removes staging on failure, and refuses any existing target;
- `--verify-existing` performs a read-only hash/size/usage/manifest-count-chain audit of an already published split and cannot rewrite files or count test lines; with paired `--run-id`/`--output-root` it writes only `<output_root>/<run_id>/formal_split_audit/split_audit.json` plus a run envelope;
- RED fixtures wrap test bytes in a sentinel that allows only bounded binary `read(chunk_size)`, and deliberately set physical LF count different from the manifest `row_count`; build and verification must preserve/report the manifest count, proving that no hidden line counter or parser ran;
- legacy non-formal calls without `--require-versioned-manifest` remain compatible.

Freeze the canonical formal split manifest to the following exact schema. Every `int` is non-boolean and nonnegative, every `sha256` is an exact 64-character lowercase hexadecimal string, every mapping rejects missing/extra keys, and no field may be inferred from decoded test rows. Logical paths follow the two disjoint namespaces defined immediately after the schema rather than one common resolution root:

```text
top-level exact keys:
  {artifact_kind, count_closure, data_manifest, include_qualitative,
   logical_root, outputs, pack_config, schema_version, sessions, source_merged}

artifact_kind = "idsafe_motion_samples_split_manifest"
schema_version = exact int 1
logical_root = authenticated data manifest logical_root
include_qualitative = exact bool copied from the authenticated data manifest
data_manifest = the envelope manifest record copied byte-for-value unchanged:
  {logical_path="manifest.json", sha256, size_bytes, row_count=1,
   schema="idsafe_motion_pack_manifest_v2"}
pack_config = authenticated data manifest source_pack.config copied unchanged:
  {logical_path, sha256, size_bytes, row_count, schema}
source_merged = authenticated data manifest merged_samples copied unchanged:
  {logical_path, sha256, size_bytes, row_count, schema}
outputs = exact keys {train, val, test}; each role is exactly:
  {logical_path, sha256, size_bytes, row_count,
   schema="motion_prediction_samples_jsonl_v1", usage}
  where usage equals its key and logical_path is respectively
  splits/motion_samples_train.jsonl,
  splits/motion_samples_val.jsonl, or
  splits/motion_samples_test.jsonl
sessions = authenticated manifest order; every item is exactly:
  {session_id, usage, source_motion_samples, input_row_count, excluded_row_count}
  where source_motion_samples is the exact five-key clips[].motion_samples record;
  train/val/test use input_row_count=source row_count and excluded_row_count=0;
  qualitative_only with include_qualitative=false uses 0/0 and is never opened;
  qualitative_only with include_qualitative=true uses source row count/source row count
  and is excluded from every output
count_closure = exactly:
  {merged_row_count, train_row_count, val_row_count, test_row_count,
   excluded_row_count}
```

This manifest has no seed, ratios, absolute/physical/staging paths, run/time/host fields, self-hash, summaries, class/history/future distributions or test-derived statistics. Its on-disk file is declared externally as schema `idsafe_motion_samples_split_manifest_v1`.

Path namespace is exact and fail-closed. All pack objects and outputs -- `data_manifest.logical_path`, `source_merged.logical_path`, every `sessions[].source_motion_samples.logical_path`, every `outputs.*.logical_path`, audit `split_manifest.logical_path` and its `verified_outputs` records -- are pack-relative POSIX identities and resolve only beneath the authenticated pack root. `pack_config.logical_path` is the sole project-input exception: it remains the Task 2-authenticated portable `PROJECT_ROOT`-relative identity `configs/public_video_v2.yaml`, resolves only beneath `PROJECT_ROOT`, must resolve equal to the explicitly supplied `--pack-config`, and is checked against that file's exact bounded raw bytes/hash/size; it must never be joined to the pack root. Conversely, no pack-object path may be resolved beneath `PROJECT_ROOT`. Every stored logical path in either namespace rejects absolute paths, drive-qualified paths, UNC forms, backslashes and `.` or `..` segments before any file open or staging creation.

Freeze `split_audit.json` to a separate canonical safe schema:

```text
top-level exact keys:
  {artifact_kind, count_closure, data_manifest, schema_version,
   split_manifest, status, test_policy, verified_outputs}

artifact_kind = "formal_split_audit"
schema_version = exact int 1
status = "pass"
data_manifest = exact split-manifest data_manifest record
count_closure = exact split-manifest count_closure record
split_manifest = exactly:
  {logical_path="splits/motion_samples_split_manifest.json", sha256, size_bytes,
   row_count=1, schema="idsafe_motion_samples_split_manifest_v1"}
verified_outputs = exact keys {train, val, test}; each value is the matching exact
  six-key split-manifest output record after bounded byte SHA-256/size verification
test_policy = exactly:
  {mode="bounded_binary_structural_only",
   row_count_authority="data_manifest.clips[].motion_samples.row_count",
   rows_decoded=false}
```

The audit has no run/time/host/physical/staging fields and no self-hash; paired `--run-id`/`--output-root` puts those runtime fields only in a separate run envelope. RED fixtures require the audit's exact top-level and nested schemas and reject missing/extra keys, type coercion, schema mismatch and any test-derived field. Verification without the paired run arguments writes nothing; with the pair it exclusively creates `<output_root>/<run_id>/formal_split_audit/` and writes only `split_audit.json` plus that runtime envelope.

- [ ] **Step 2: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_split_motion_samples -v
```

Expected after implementation: all formal and legacy tests pass. RED covers envelope-only tampering, manifest-only tampering, envelope/manifest extra keys and coerced scalar types, wrong envelope/data/split/audit schema versions, manifest-record mismatch, logical-root mismatch, post-snapshot envelope/manifest drift, and exact split/audit schemas. Confused-root fixtures place a byte-identical decoy at `<pack_root>/configs/public_video_v2.yaml`, pass an explicit byte-identical config copy outside the authenticated `PROJECT_ROOT` identity, and place pack-object decoys beneath `PROJECT_ROOT`; all are rejected or remain unopened, proving project-input and pack-object resolution cannot substitute for each other. Separate fixtures reject absolute, drive-qualified, UNC, backslash and dot-segment logical paths. Every such failure occurs before any test row parser; preflight failures create no staging, drift failures clean owned staging, and all failures leave zero staging directories.

- [ ] **Step 3: Keep the training config blind to test**

The formal training config contains only `train_samples_path`, `val_samples_path`, `split_manifest`, `data_version_manifest` and `pack_config`. It must not contain `test_samples_path`, test metrics or a test threshold. Preserve the historical 6 epochs, seed 42, model contract and `--reinit-schedule` behavior.

- [ ] **Step 4: Commit, then publish the real split once**

```powershell
git add scripts/split_motion_samples.py tests/test_split_motion_samples.py configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml
git diff --cached --check
git commit -m "feat: 固化 idsafe 数据划分契约"
git status --porcelain=v1 --untracked-files=all
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest
py -3.11 scripts/split_motion_samples.py --input datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/merged_motion_samples.jsonl --output-dir datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits --pack-config configs/public_video_v2.yaml --data-manifest datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json --require-versioned-manifest --verify-existing
```

Expected: tracked worktree is clean before publication; the first split command authenticates the current canonical manifest through pack-local `build_envelope.json`, publishes once, and copies the authenticated envelope manifest record into the exact-schema split manifest; the second default-build command fails with an explicit refusal to overwrite; the third command succeeds as a read-only verification after the same unified envelope/manifest snapshot and terminal drift closure. Capture file and directory mtimes before verification and require exact equality afterward, zero split staging directories, and zero formal test-row parser/summarizer or builder-formal-verifier calls. Do not delete the published split to make a rerun pass.

---

### Task 4: Compare packs and centralize the idsafe state machine

**Files:**
- Create: `src/prediction/idsafe_lineage.py`
- Create: `src/prediction/idsafe_control_plane.py`
- Create: `scripts/compare_motion_packs.py`
- Create: `scripts/publish_idsafe_control_record.py`
- Create: `tests/test_idsafe_lineage.py`
- Create: `tests/test_idsafe_control_plane.py`
- Create: `tests/test_compare_motion_packs.py`
- Create: `configs/idsafe_pack_comparison.yaml`
- Create: `configs/idsafe_legacy_inventory_lock.yaml`

**Interfaces:**
- Consumes: Task 2's exact schema-v2 `clips[].source_frames = {logical_path, sha256, size_bytes, row_count, schema}` producer interface and its raw source-pack authority. Task 4 must not reconstruct, reinterpret or substitute this record from canonical `clips[].frames`, the old manifest or path resolution against the idsafe target.
- Produces: canonical physical full-pack structural `pack_comparison.json` with train/val derived statistics but test structural inventory only, an independently hashed canonical val-only `selection_pack_view.json` for selection, run envelope, and one validated initial lineage state with its exact allowed next state. Only the top-level parent publisher may update the fixed comparison index after the child succeeds; candidate bundle/index publication is not implemented until Task 5.

- [ ] **Step 1: Separate initial lineage states from real transitions**

```text
initial lineage states:
  equivalent_unbound_retrain_required
  data_changed_retrain_required

allowed real transitions:
equivalent_unbound_retrain_required -> candidate_trained_selection_required
data_changed_retrain_required      -> candidate_trained_selection_required
candidate_trained_selection_required -> candidate_configs_frozen_selection_required
candidate_configs_frozen_selection_required -> candidate_selected
candidate_configs_frozen_selection_required -> candidate_rejected_m2_blocked
candidate_selected -> m2_evidence_complete
candidate_selected -> candidate_release_blocked_after_frozen_test
```

Task 4 emits exactly one canonical initial-state object containing `initial_state` and `allowed_next_states: [candidate_trained_selection_required]`. It must contain no `from_state`, `previous_state`, `null`, sentinel genesis state or `None -> state` pseudo-transition. Implement separate `validate_initial_lineage_state(...)` and `validate_transition(from_state, to_state)` paths; RED tests reject treating absence of prior state as a transition. `equivalent_unbound_retrain_required` requires equal merged bytes, all three split bytes and identical session mapping, but an old checkpoint without original input provenance. Any valid data difference produces `data_changed_retrain_required`; equal counts alone never imply equivalence. There is no transition from either final blocked state back to selection within the same test-access cycle.

- [ ] **Step 2: Write failing comparison and state tests**

Create tracked `configs/idsafe_legacy_inventory_lock.yaml` as the only safe projection of the historical `public_video_v2_bytetrack` pack. It has no timestamp or physical path and contains exact object records `{logical_path, sha256, size_bytes, row_count, schema}` for source config, historical derivation recipe, old pack manifest, merged samples, old split manifest, every aggregate split and exactly ten old pack-local frozen-frame files; split records additionally bind exact `usage`, and an exact `session_usage` mapping covers all ten declared sessions. Freeze these already-verified aggregate values without parsing the old manifests again:

```text
configs/public_video_v2.yaml
  size_bytes=4740
  sha256=aea7c8bb643660aa7a6173ec81b9b1d47095d7c015c9bb07fe2b192f3b392466
  row_count=1, schema=source_pack_config_yaml_v1
configs/public_video_v2_bytetrack.yaml
  size_bytes=985
  sha256=7d770f1dc7567881b2d405dc1553f9d2c6cb8d6d51473e06f03f9bd6fe685437
  row_count=1, schema=derived_pack_recipe_yaml_v1
datasets/motion_samples/public_video_v2_bytetrack/manifest.json
  size_bytes=37412
  sha256=c48ed6adc499663e4ed556028066c64d35a6676d51f9e9aba0ecf8079f8e3d2f
  row_count=1, schema=legacy_motion_pack_manifest_v1
datasets/motion_samples/public_video_v2_bytetrack/merged_motion_samples.jsonl
  size_bytes=177400928
  sha256=9d262495c6355a397c0a1d837ee143c766e031dd9a1c3e451cf391065499b1ef
  row_count=13662, schema=motion_prediction_samples_jsonl_v1
datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_split_manifest.json
  size_bytes=2121
  sha256=e2e83d5bc1ee21ff9ba61971fefb73e2fa48ab9e60d0a4474fce5e6a32670b7f
  row_count=1, schema=legacy_motion_split_manifest_v1
datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_train.jsonl
  size_bytes=138353325
  sha256=ada4d75d0d5e5fd48614330f5aa23e7ced57634644c4bb64811c32a7600528ec
  row_count=10649, schema=motion_prediction_samples_jsonl_v1, usage=train
datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_val.jsonl
  size_bytes=12632355
  sha256=0fe6fb2625ad46f609963588057e0f01a7ac50ef9429e9b13d96a95158a7c51e
  row_count=975, schema=motion_prediction_samples_jsonl_v1, usage=val
datasets/motion_samples/public_video_v2_bytetrack/splits/motion_samples_test.jsonl
  size_bytes=26415248
  sha256=6e541f09641ab25271ddc5f7ca7687e9536a6bbf3b78aa3788c47933b0df5617
  row_count=2038, schema=motion_prediction_samples_jsonl_v1, usage=test
```

The lock's exact session mapping is train = `mixkit_3428_street_people_dusk`, `mixkit_4000_busy_street_fast`, `mixkit_42368_highway_sunny`, `mixkit_4331_traffic_rainy_night`, `mixkit_4332_times_square_rainy_night`; val = `mixkit_42039_night_traffic_car_view`, `mixkit_4401_crosswalk_crowd`; test = `mixkit_2026_dark_tunnel`, `mixkit_4442_times_square_sunny`; qualitative_only = `mixkit_40917_junction_movement`. The tracked lock must explicitly enumerate exactly one `datasets/motion_samples/public_video_v2_bytetrack/clips/<session_id>/frames.jsonl` object record for each of those ten sessions, with no wildcard, implicit directory inventory or runtime-added entry.

Each old pack-local frames file is the historical recipe's raw frozen `copy2` object. Before its lock record is accepted, the Task 4 materializer/verifier must locate the same session's schema-v2 `clips[].source_frames` declaration, resolve its current frozen object through the verified source-pack authority/root rather than the idsafe target root, and verify that source against its declared SHA-256/size. It then computes the old file's SHA-256/size with bounded positive-size binary reads, requires both to equal `clips[].source_frames`, and compares the two physical files byte-for-byte with the same bounded reads. Only after exact byte equality may the old record inherit `row_count` and `schema` from `clips[].source_frames`; neither side is decoded, iterated as JSONL or counted by LF. It is forbidden to use schema-v2 `clips[].frames` as this authority: those are canonical rewritten bytes and may differ from the frozen raw source. RED fixtures require all 10/10 `source_frames` bindings to pass and make a same-session `clips[].frames` substitution fail even when that canonical object is otherwise valid.

The lock also contains the only safe legacy tracker projection. Its positive tracker values are derived exclusively from the exact-hashed historical recipe rather than old `manifest.json`; provenance dimensions not bound by that recipe are forced to `legacy_unbound`:

```yaml
tracker_projection:
  tracker_type: byte_track
  byte_track_frame_rate: 30
  byte_track_high_threshold: 0.25
  byte_track_low_threshold: 0.10
  byte_track_new_track_threshold: 0.25
  byte_track_buffer: 30
  byte_track_match_threshold: 0.80
  byte_track_fuse_score: true
  adapter_scope: legacy_unbound
  backend_scope: legacy_unbound
  assignment_scope: legacy_unbound
  instance_scope: legacy_unbound
```

Exact recipe hash/key/type/value mismatch fails closed. `legacy_unbound` is an explicit unknown/unsupported provenance value: comparison must not translate it into an adapter/backend version, class-isolated assignment, per-instance internal-ID scope or any `instance_safe` claim.

The old `manifest.json` and `motion_samples_split_manifest.json` contain previously observed test summaries, so comparison may only fixed-size binary-hash their complete raw bytes against the lock; it must never JSON-parse them or copy any embedded summary. Old test split is likewise fully opaque: fixed-size binary SHA-256/size only, with row count and usage copied from the tracked lock. New test objects are equally opaque and take count only from the schema-v2 data-manifest-to-split-manifest chain. For either generation, test “schema validation” means exact safe object-record key/type and declared-schema validation, never row-level validation. Train/val statistics may parse only the two exact-hashed aggregate train/val split JSONL files; comparison never opens any legacy per-clip motion-samples or diagnostics file, regardless of usage.

The physical full-pack comparison consumes the tracked lock as its only semantic source for the legacy pack and records `legacy_inventory_lock_sha256`; physical legacy objects are opened solely to verify their declared raw bytes or, for the locked aggregate train/val splits, to derive permitted statistics after verification. It covers locked source-config/recipe/frozen-frame hashes, safe tracker projection, merged/split hashes and safe usage/session mapping without parsing the old manifest. Train/val class/session and other sample-level statistics must be computed only from the locked aggregate splits; any statistic requiring per-clip samples or diagnostics is omitted. For test, pre-selection output contains only logical path, byte SHA-256, size, authoritative row count, usage and declared schema. A row-parser sentinel permits only the dedicated bounded binary digest helper and fails on text decoding, JSONL iteration, newline counting or label/sample deserialization. Test class labels, track lengths, velocities, associations and all numeric quality statistics are absent until the one granted final-test child.

The comparison is frozen data-audit evidence only and is never passed to the selector. The same child separately emits `selection_pack_view.json` with `artifact_kind: val_only_selection_view`, full comparison SHA-256 as lineage only, val manifest/session hashes, val class/scene membership and val-only summary fields. It contains no test partition, test session ID, test count, test metric, per-clip test field or `selection_pack_view_sha256` self-field. After writing canonical bytes, the child computes the file SHA-256 and records it in the external `pack_comparison/control_record.json`; canonical lineage decision/evaluation/selection objects copy that externally verified digest. Source frames drift, session usage drift, duplicate sessions, missing fields or NaN/Infinity fail closed. Same inputs produce identical canonical bytes/digest; changing any view byte makes control-record and downstream lineage verification fail.

Freeze the Task 4 schemas before implementation. Every mapping below rejects missing or extra keys; every integer is exact non-boolean and nonnegative; hashes are lowercase 64-hex; all canonical JSON uses UTF-8, sorted keys, compact separators and one trailing LF. A `safe_object` is exactly `{logical_path, sha256, size_bytes, row_count, schema}`. A `split_object` is exactly the same five keys plus `usage`, whose value equals its partition key. Canonical child-artifact paths are relative to the run root and start with `pack_comparison/`; tracked input paths are portable `PROJECT_ROOT`-relative paths. Neither namespace accepts absolute, drive/UNC, backslash, ADS, device-name or dot-segment paths.

The tracked comparison config is exactly:

```text
top-level keys:
  {artifact_kind, schema_version, legacy_inventory_lock, idsafe_recipe,
   idsafe_data_manifest, idsafe_split_manifest,
   expected_legacy_logical_root, expected_idsafe_logical_root,
   legacy_checkpoint_input_provenance}
artifact_kind = "idsafe_pack_comparison_config"
schema_version = 1
legacy_inventory_lock = "configs/idsafe_legacy_inventory_lock.yaml"
idsafe_recipe = "configs/public_video_v2_bytetrack_idsafe_v2.yaml"
idsafe_data_manifest =
  "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/manifest.json"
idsafe_split_manifest =
  "datasets/motion_samples/public_video_v2_bytetrack_idsafe_v2/splits/motion_samples_split_manifest.json"
expected_legacy_logical_root = "public_video_v2_bytetrack"
expected_idsafe_logical_root = "public_video_v2_bytetrack_idsafe_v2"
legacy_checkpoint_input_provenance = "legacy_unbound"
```

Before any motion object is opened, the comparison child derives the sibling pack-local `build_envelope.json` from the fixed idsafe manifest path and authenticates one bounded immutable metadata snapshot in this order: canonical exact-schema build envelope -> its five-key manifest record -> canonical schema-v2 manifest bytes -> canonical formal split-manifest bytes. It requires `split_manifest.data_manifest` to equal the envelope manifest record byte-for-value, `split_manifest.pack_config == manifest.source_pack.config`, `split_manifest.source_merged == manifest.merged_samples`, and every split session/usage/count/output record to equal the manifest-derived Task 3 authority. This is a dedicated structural consumer and must not call the builder formal verifier or any legacy/test row reader. Envelope, manifest, split manifest, source config, idsafe recipe, legacy lock, every bounded binary input and every permitted parsed train/val input are descriptor-bound snapshots; immediately before child publication they are re-opened and must retain plain ancestry, opened-fd identity, exact bytes/hash/size and authority relationships. Synchronized manifest/split/object substitution, even if internally self-consistent, therefore fails against the envelope and tracked-input chain.

The tracked legacy lock is exactly:

```text
top-level keys:
  {artifact_kind, schema_version, logical_root, objects, frozen_frames,
   session_usage, tracker_projection, legacy_checkpoint_input_provenance}
artifact_kind = "idsafe_legacy_inventory_lock"
schema_version = 1
logical_root = "public_video_v2_bytetrack"
objects exact keys =
  {source_config, recipe, pack_manifest, merged_samples, split_manifest, splits}
objects.splits exact keys = {train, val, test}; values are split_object
frozen_frames = manifest-order list of exactly ten items, each exactly
  {session_id, object}; object is safe_object and its logical path is the fixed
  legacy PROJECT_ROOT-relative frames path
session_usage = exact ten-key session-to-role mapping
tracker_projection = the exact twelve-key mapping frozen above
legacy_checkpoint_input_provenance = "legacy_unbound"
```

`pack_comparison.json` is schema `idsafe_pack_comparison_v1` and has exact top-level keys:

```text
{artifact_kind, schema_version, comparison_config, legacy_inventory_lock,
 legacy, idsafe, byte_equivalence, train_val_statistics, test_policy}
artifact_kind = "idsafe_pack_comparison"
schema_version = 1
comparison_config and legacy_inventory_lock = safe_object
legacy exact keys =
  {logical_root, source_config, recipe, pack_manifest, merged_samples,
   split_manifest, splits, frozen_frames, session_usage, tracker_projection,
   legacy_checkpoint_input_provenance}
idsafe exact keys =
  {logical_root, source_config, recipe, data_manifest, merged_samples,
   split_manifest, splits, source_frames, session_usage, tracker_contract}
legacy.splits and idsafe.splits exact keys = {train, val, test}; values are split_object
legacy.frozen_frames and idsafe.source_frames are sorted ten-item lists of
  {session_id, object}; only bounded-byte verified source_frames may enter
byte_equivalence exact keys =
  {merged_bytes_equal, train_bytes_equal, val_bytes_equal, test_bytes_equal,
   session_usage_equal, all_data_bytes_and_sessions_equal}
train_val_statistics exact keys = {legacy, idsafe}; each generation is exactly
  {train, val}; each partition summary is exactly
  {row_count, session_count, session_ids, class_counts,
   history_length_counts, future_length_counts}
test_policy exactly =
  {mode="bounded_binary_structural_only",
   old_row_count_authority="legacy_inventory_lock.objects.splits.test.row_count",
   new_row_count_authority="data_manifest.clips[].motion_samples.row_count",
   rows_decoded=false}
```

Every value in `byte_equivalence` and `test_policy.rows_decoded` is an exact bool. `all_data_bytes_and_sessions_equal` is exactly the logical AND of the other five equivalence booleans; no implementation may set it independently. Object schemas are field-constant: comparison config `idsafe_pack_comparison_config_yaml_v1`, legacy lock `idsafe_legacy_inventory_lock_yaml_v1`, legacy manifest `legacy_motion_pack_manifest_v1`, legacy split manifest `legacy_motion_split_manifest_v1`, idsafe data manifest `idsafe_motion_pack_manifest_v2`, idsafe split manifest `idsafe_motion_samples_split_manifest_v1`, motion JSONL `motion_prediction_samples_jsonl_v1`, frames JSONL `frame_detections_jsonl_v1`, comparison `idsafe_pack_comparison_v1`, view `val_only_selection_view_v1`, initial state `idsafe_initial_lineage_state_v1`, control record `idsafe_pack_comparison_control_record_v1`, and index `idsafe_pack_comparison_index_v1`. Every safe/split object validator receives and enforces the expected constant rather than accepting an arbitrary non-empty schema.

Statistics parse only already-authenticated aggregate train/val files. `session_ids`, class keys and length keys are sorted; class is the last history state's `class_name`, matching the historical splitter summary. Physical parsed row count and session membership must equal their authority. No statistics mapping has a `test` key.

`selection_pack_view.json` is schema `val_only_selection_view_v1` and has exact keys:

```text
{artifact_kind, schema_version, full_comparison, data_manifest, split_manifest,
 val_split, val_sessions, val_session_membership_sha256,
 val_class_membership, val_scene_membership, val_summary}
artifact_kind = "val_only_selection_view"
schema_version = 1
full_comparison = safe_object for
  "pack_comparison/pack_comparison.json" with schema idsafe_pack_comparison_v1
data_manifest and split_manifest = authenticated safe_object records
val_split = the exact idsafe val split_object
val_sessions = sorted list; every item is exactly
  {session_id, scene_tags, source_motion_samples}
val_session_membership_sha256 = SHA-256 of canonical(val_sessions)
val_class_membership = sorted keys of val_summary.class_counts
val_scene_membership = sorted mapping from authenticated scene tag to sorted
  val session IDs
val_summary = the exact idsafe val partition summary
```

The view contains no full comparison payload, test partition/session/count/scene/class field, runtime field or self-hash. The only full-comparison value is its external object record.

`validate_selection_pack_view` is an authority-aware consumer, not a digest-only helper. Its exact call supplies canonical `raw` view bytes, the exact control record, and required keyword-only canonical `pack_comparison_raw`, `data_manifest_raw` and `split_manifest_raw` bytes. It authenticates all four byte strings against the control records before requiring `view.val_split == split_manifest.outputs.val`, `view.val_sessions` to equal the sorted `usage=val` data-manifest projection, and `view.val_summary == pack_comparison.train_val_statistics.idsafe.val`. Omitting any authority or synchronously re-signing a view that disagrees with those authorities fails closed.

The child also emits `initial_lineage_state.json`, `control_record.json` and `run_envelope.json`. Their exact schemas are:

```text
initial_lineage_state.json (schema idsafe_initial_lineage_state_v1):
  {artifact_kind, schema_version, initial_state, allowed_next_states,
   pack_comparison, selection_pack_view, legacy_inventory_lock_sha256,
   data_manifest_sha256, split_manifest_sha256, data_equivalence,
   legacy_checkpoint_input_provenance}
  artifact_kind = "idsafe_initial_lineage_state"
  initial_state is one of the two initial states
  allowed_next_states = ["candidate_trained_selection_required"]
  pack_comparison and selection_pack_view = exact safe_object records
  data_equivalence equals byte_equivalence.all_data_bytes_and_sessions_equal
  legacy_checkpoint_input_provenance = "legacy_unbound"
  schema_version = exact int 1; data_equivalence = exact bool and equals the
    comparison conjunction; every SHA field is exact lowercase 64-hex

control_record.json (schema idsafe_pack_comparison_control_record_v1):
  {artifact_kind, schema_version, status, comparison_config,
   legacy_inventory_lock, data_manifest, split_manifest, pack_comparison,
   selection_pack_view, initial_lineage_state}
  artifact_kind = "idsafe_pack_comparison_control_record"
  schema_version = exact int 1; status = "pass";
  every other value is an exact safe_object with its field-constant schema

run_envelope.json (runtime-only schema idsafe_pack_comparison_run_envelope_v1):
  {artifact_kind, schema_version, status, run_id, component, command,
   started_at_utc, completed_at_utc, git_revision, git_dirty, control_record}
  artifact_kind = "idsafe_pack_comparison_run_envelope"
  schema_version = exact int 1; component = "pack_comparison"; status = "pass"
  run_id is one portable component; command is a non-empty ordered list of exact
    strings; started_at_utc/completed_at_utc are RFC3339 UTC strings ending Z;
  git_revision is lowercase 40-hex; git_dirty is exact bool
  control_record = exact safe_object
```

Canonical data artifacts contain no run/time/host/physical/staging fields. The child writes exactly the five files above inside an exclusively created `pack_comparison/` component. The output root must already exist and be plain. The four canonical files before the envelope form the complete object-record chain; publication descriptor-rehashes their actual bytes as the final canonical check. `run_envelope.json` has no self/external record: it is compared to the in-memory expected canonical bytes after write, followed by no mutating callback. Foreign/replaced directories are preserved.

Every run root has one exact canonical `run_context.json` shared by all formal children:

```text
{artifact_kind, schema_version, run_id, git_revision, git_dirty,
 git_dirty_paths, git_dirty_content_sha256, owner_mode}
artifact_kind = "idsafe_run_context"
schema_version = exact int 1
run_id = one portable component
git_revision = current lowercase 40-hex commit
git_dirty = exact bool
git_dirty_paths = sorted unique portable PROJECT_ROOT-relative paths
git_dirty_content_sha256 = SHA-256 of the canonical sorted
  {path, status, blob_sha256} dirty-entry list, or canonical empty-list hash
owner_mode = one of
  {standalone_pretraining, selection_staging, authority_parent}
```

Task 4 adds required `--run-owner-mode {standalone_pretraining,selection_staging,authority_parent}`. `standalone_pretraining` and `selection_staging` may exclusively bootstrap a missing run root plus context; `authority_parent` requires the parent-created root/context to exist and never bootstraps it. A bootstrap failure removes context/root only when both identities and exact owned bytes still match and no foreign entry exists. Any existing root is joined only when its context owner mode equals the flag and exact run ID, current revision, dirty flag/paths/content hash and schema match. An existing root without the exact context is rejected. Later evaluator/selector children join a `selection_staging` context only after the same checks; authority children join only `authority_parent`. Tasks 9-11 reuse this schema and may never append to a closed/sealed run. In every mode `pack_comparison/` is exclusive and never overwritten.

Path authority is field-specific and must be implemented as four separate resolvers:

```text
PROJECT_ROOT-relative tracked inputs:
  comparison config and its locator values idsafe_data_manifest /
  idsafe_split_manifest, legacy lock, every legacy lock object, idsafe recipe,
  source config
idsafe-pack-relative objects:
  after resolving the config locators: sibling build envelope and embedded
  manifest.json / splits/... records, canonical frames/motion/diagnostics,
  merged and split objects
raw-source-pack-relative objects:
  idsafe clips[].source_frames only, resolved beneath the authenticated recipe
  source_root after requiring source_config.pack.output_root to equal it
run/output-root-relative artifacts:
  pack_comparison/* and fixed-index runs/<run_id>/pack_comparison/* records
```

No token may cross resolver domains. In particular identical `clips/<session>/frames.jsonl` tokens for `source_frames` and canonical `frames` resolve under different authenticated roots. All four resolvers reject path escape, alternate root, symlink/junction/reparse at any ancestor, ADS/device names, source aliases and post-snapshot replacement. Confused-root RED fixtures place byte-identical decoys in every other domain and require zero opens there.

The fixed global `outputs/idsafe_pretraining/pack_comparison_index.json` is exact canonical schema `idsafe_pack_comparison_index_v1`:

```text
{artifact_kind, schema_version, control_record, pack_comparison,
 selection_pack_view, initial_lineage_state}
artifact_kind = "idsafe_pack_comparison_index"
schema_version = 1
all four values are safe_object records whose logical paths are relative to
outputs/idsafe_pretraining and begin
  runs/<run_id>/pack_comparison/
```

The parent publisher accepts only a source matching that fixed run-local shape, reopens and validates the complete control-record chain under one per-key cross-process lock, and exclusively publishes the fixed index. Identical existing canonical bytes are an idempotent no-op; different bytes fail closed. The index is a non-authoritative pointer and contains no copied train/val/test statistics.

The source boundary is exact: after normalization and plain-ancestry checks, publisher input must be
`PROJECT_ROOT/outputs/idsafe_pretraining/runs/<portable_run_id>/pack_comparison/control_record.json`; no other output root or equivalent external copy is accepted. Its exact run context must also have `owner_mode == "standalone_pretraining"`; a byte-equivalent comparison bootstrapped as `selection_staging` or joined as `authority_parent` is not eligible for the fixed pretraining index. Before constructing the index and again immediately before atomic target publication, it descriptor-binds and rehashes the control record, comparison, view and initial-state chain, validates the exact component inventory plus run context/revision, and requires every logical path/hash/size/schema to match. The fixed target lock serializes publishers but is never treated as a source lock. RED covers external same-byte source copies, ancestor reparse, source component replacement, synchronized control/artifact tampering and source drift while waiting for the target lock.

“Complete source chain” in the previous paragraph additionally includes every control-record input safe object: comparison config, legacy lock, data manifest and split manifest. The publisher parses only the exact-hashed comparison config to resolve the tracked idsafe manifest locator, then repeats the bounded `build_envelope -> manifest -> split_manifest.data_manifest` authentication and revalidates the tracked recipe/source-config bindings. It bounded-hashes every current physical object represented in the comparison (legacy locked inventory, idsafe merged/splits/source_frames and train/val/test split objects) against the canonical comparison without re-parsing old manifests or any test row. The first complete snapshot occurs before waiting for the target lock; the second occurs while holding it immediately before index publication. Thus the index is a pointer to evidence whose generated artifacts and direct input authorities are both still current, rather than merely a historical snapshot.

Add paired CLI semantics:

```text
--run-id idsafe_fixture_run --output-root outputs/test_runs --run-owner-mode standalone_pretraining
```

The paired path flags plus owner mode write root-level `run_context.json` only when this child validly bootstraps the run, then write only `outputs/test_runs/idsafe_fixture_run/pack_comparison/`; a joined run writes only the component. Either path flag alone, a missing owner mode, or an owner-mode/context mismatch fails. RED tests materialize the view digest from exact on-disk bytes, reject a self-hash field and catch one-byte tampering before evaluator/selector use. Output-confinement proves the child cannot update `pack_comparison_index.json` or any other run-root-external path. Task 4 parent-control-plane tests cover only fixed `pack_comparison_index` publication plus common per-key lock, atomic-file and canonical target-resolution primitives. The publisher CLI accepts no `--target` or `--target-root`; `--kind pack-comparison-index` internally resolves exactly `outputs/idsafe_pretraining/pack_comparison_index.json`. A pure `candidate_bundle_target(sha256)` resolver may validate a 64-hex digest and derive the fixed content-addressed path for Task 5, but Task 4 does not validate, copy or publish a candidate bundle/index.

- [ ] **Step 3: Implement, verify and commit**

```powershell
py -3.11 -m unittest tests.test_idsafe_lineage tests.test_idsafe_control_plane tests.test_compare_motion_packs -v
git add src/prediction/idsafe_lineage.py src/prediction/idsafe_control_plane.py scripts/compare_motion_packs.py scripts/publish_idsafe_control_record.py tests/test_idsafe_lineage.py tests/test_idsafe_control_plane.py tests/test_compare_motion_packs.py configs/idsafe_pack_comparison.yaml configs/idsafe_legacy_inventory_lock.yaml
git diff --cached --check
git commit -m "test: 增加 idsafe 数据版本差异证据"
```

Expected: canonical payload is deterministic; run envelope records run ID, UTC times, command and current git state separately. Tests prove the exact historical recipe and safe `legacy_unbound` tracker projection, explicit 10/10 old-frame-to-schema-v2-`source_frames` bounded byte equality, refusal to bind canonical `clips[].frames`, aggregate-only train/val parsing, opaque old manifests/test objects, lock-hash lineage, rejection of null/genesis transitions, and comparison-index-only publication at this boundary.

- [ ] **Step 4: Produce the non-authoritative pretraining lineage decision**

```powershell
$pretrainRunId = "idsafe_pretrain_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$pretrainOutputRoot = "outputs/idsafe_pretraining/runs"
py -3.11 scripts/compare_motion_packs.py --config configs/idsafe_pack_comparison.yaml --run-id $pretrainRunId --output-root $pretrainOutputRoot --run-owner-mode standalone_pretraining
if ($LASTEXITCODE -ne 0) { throw "pack comparison child failed" }
$comparisonRecord = "$pretrainOutputRoot/$pretrainRunId/pack_comparison/control_record.json"
py -3.11 scripts/publish_idsafe_control_record.py --kind pack-comparison-index --source $comparisonRecord
```

Expected: child writes immutable structural full-pack comparison plus val-only view inside its run root and exits; only afterward the top-level parent publisher atomically updates its internally fixed `outputs/idsafe_pretraining/pack_comparison_index.json` as a non-authoritative pointer. The initial state is exactly one of `equivalent_unbound_retrain_required` or `data_changed_retrain_required`, with only `candidate_trained_selection_required` declared as its next state and no pseudo-transition. Test contributes only lock/manifest/byte-level structural identity; no old manifest/split summary or test row is parsed and no test-derived statistic exists before selection freeze.

---

### Task 5: Bind training to complete immutable provenance

**Files:**
- Modify: `scripts/train_motion_predictor.py`
- Modify: `src/prediction/idsafe_lineage.py`
- Modify: `src/prediction/idsafe_control_plane.py`
- Modify: `scripts/publish_idsafe_control_record.py`
- Create: `tests/test_training_provenance.py`
- Modify: `tests/test_idsafe_control_plane.py`
- Modify: `configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml`

**Interfaces:**
- Consumes: Task 4's validated initial lineage state, never a null/genesis pseudo-transition.
- Produces: immutable `input_provenance.json`, `candidate_bundle_manifest.json`, embedded checkpoint provenance, the first real transition from the exact Task 4 initial state to `candidate_trained_selection_required`, and parent-only fixed-target candidate bundle/index publication.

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

Formal training accepts paired `--run-id`/`--output-root`, `--lineage-decision` and `--require-clean-source`. It verifies and pins the Task 4 initial-state object before training, requires `allowed_next_states == [candidate_trained_selection_required]`, and records the first real transition `{from_state: <Task 4 initial_state>, to_state: candidate_trained_selection_required}`; null, absent, genesis or any alternate source/target fails before optimizer creation. It then exclusively owns `<output_root>/<run_id>/candidate/`; optimizer staging, checkpoints, provenance, terminal bundle and external `sealed_bundle_envelope.json`/`control_record.json` all remain below that component. `input_provenance.json` is written once before optimizer creation and never modified. `best.pt` and `last.pt` embed identical `training_provenance` and `input_provenance_sha256`; after computing best-checkpoint SHA-256, training derives checkpoint ID with `f"public_v2_bytetrack_idsafe_v2_{best_sha256[:12]}"`. `candidate_bundle_manifest.json` records best SHA, complete input lineage and that real transition but must not contain `candidate_bundle_sha256`.

Define `candidate_bundle_digest_v1` as SHA-256 over one canonical digest payload containing: `schema_version`, canonical `candidate_bundle_manifest.json` file SHA-256, and the fixed object records for `candidate_bundle_manifest.json`, `input_provenance.json`, `best.pt` and `last.pt`, each as `{logical_path, sha256, size_bytes}` sorted by logical POSIX path. The manifest payload and object records contain no bundle digest. External `sealed_bundle_envelope.json` stores this digest payload plus `candidate_bundle_sha256 = sha256(canonical(digest_payload))`; its digest field is therefore not in its own preimage. The control record stores sealed-envelope SHA-256 and candidate bundle digest. The child never writes `outputs/idsafe_candidates/sha256/` or global `candidate_index.json`.

Task 5 now extends the Task 4 common control-plane primitives with candidate-specific validation and publication tests. After the child exits 0, the top-level parent passes only the run-local control record to `IdsafeControlPlane.publish_candidate()`. While holding the bundle-digest lock, the parent reopens the envelope and every fixed object, recomputes the canonical digest preimage, verifies hashes/lineage, copies identical bytes into a sibling staging directory and atomically renames it to the internally resolved allowlisted `outputs/idsafe_candidates/sha256/<candidate_bundle_sha256>/`; it then holds the index lock and atomically publishes the internally fixed `outputs/idsafe_candidates/candidate_index.json` pointing to that canonical directory/digest. Neither API nor CLI accepts an arbitrary target/root. Existing identical bundle/index bytes are an idempotent no-op; a one-byte object/manifest/envelope mutation, existing same-digest directory with different bytes, conflicting index or path escape fails closed. If index publication fails after bundle publication, the verified content-addressed bundle may remain as an unreferenced immutable object and a retry is safe.

- [ ] **Step 3: Verify RED, implement and verify GREEN**

```powershell
py -3.11 -m unittest tests.test_training_provenance tests.test_idsafe_control_plane -v
```

Expected after implementation: tiny formal training proves checkpoint/provenance hashes, the first real initial-to-trained transition and `candidate_bundle_digest_v1` from on-disk fixed objects without self-reference; null/genesis state, manifest self-hash injection and one-byte tampering fail. Child output-confinement rejects canonical-root writes; Task 5 parent-publication tests cover fixed candidate targets, locks, atomic rename, idempotent same bytes, conflicting bytes and candidate bundle/envelope/index lineage, while CLI/API tests reject arbitrary target arguments; test-open sentinel remains zero.

- [ ] **Step 4: Commit training implementation before the real run**

```powershell
git add scripts/train_motion_predictor.py src/prediction/idsafe_lineage.py src/prediction/idsafe_control_plane.py scripts/publish_idsafe_control_record.py tests/test_training_provenance.py tests/test_idsafe_control_plane.py configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml
git diff --cached --check
git commit -m "feat: 绑定训练输入与 checkpoint provenance"
git status --porcelain=v1 --untracked-files=all
```

Expected: tracked worktree is clean.

- [ ] **Step 5: Train the content-addressed candidate on the clean revision**

```powershell
$pretrainIndex = Get-Content outputs/idsafe_pretraining/pack_comparison_index.json -Raw | ConvertFrom-Json
$lineageRecord = $pretrainIndex.initial_lineage_state
$lineageDecision = Join-Path "outputs/idsafe_pretraining" $lineageRecord.logical_path
$lineageItem = Get-Item -LiteralPath $lineageDecision
$lineageSha = (Get-FileHash -LiteralPath $lineageDecision -Algorithm SHA256).Hash.ToLowerInvariant()
if ($lineageSha -ne $lineageRecord.sha256 -or $lineageItem.Length -ne $lineageRecord.size_bytes -or $lineageRecord.schema -ne "idsafe_initial_lineage_state_v1") { throw "initial lineage state index binding failed" }
$trainRunId = "idsafe_train_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$trainOutputRoot = "outputs/idsafe_candidate_runs"
py -3.11 scripts/train_motion_predictor.py --config configs/target_domain_finetune_public_v2_bytetrack_idsafe_v2.yaml --reinit-schedule --lineage-decision $lineageDecision --run-id $trainRunId --output-root $trainOutputRoot --require-clean-source
if ($LASTEXITCODE -ne 0) { throw "candidate training child failed" }
$candidateRecord = "$trainOutputRoot/$trainRunId/candidate/control_record.json"
py -3.11 scripts/publish_idsafe_control_record.py --kind candidate-publication --source $candidateRecord
```

Expected: child writes only `$trainOutputRoot/$trainRunId/candidate/`. Parent publication derives both candidate targets internally, creates/verifies the immutable content-addressed bundle, then creates/updates the fixed `outputs/idsafe_candidates/candidate_index.json`. The bundle manifest preserves Task 4 initial retrain reason, the first real transition, checkpoint/input lineage and state `candidate_trained_selection_required`, explicitly without `candidate_bundle_sha256`; the external sealed envelope, control record, content-addressed directory and candidate index preserve the materialized bundle digest. No test row was observed. Later gates resolve and verify the canonical bundle itself, never trust the pointer.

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
- Consumes: immutable candidate bundle, exact candidate-bound evaluation config, canonical val-only selection view and its external comparison control record; never consumes the full-pack comparison as model-selection evidence.
- Produces: canonical `selection_evaluation_manifest.json` from val only and, only after selection freeze plus a parent-issued test-access grant, one child-owned pair `final_test_data_audit.json` and `final_test_regression_report.json` from the same test-row load.

- [ ] **Step 1: Make every evaluation child same-run aware**

Add paired `--run-id` and `--output-root` to baseline, uncertainty and idsafe evaluation. Formal mode ignores fixed config output paths and writes component-owned files under the shared run root with exclusive creation. Run envelopes record run ID, component, current git revision, raw command, child start/end/exit and physical output location. Canonical evaluation payloads record the exact raw config SHA-256, canonical effective config SHA-256, selection-view SHA-256, semantic source/input hashes, logical paths and metrics; they exclude git revision, dirty state, raw argv, run ID, time and physical root. Task 10 must materialize and commit the final candidate-bound config bytes before either staging or authority, so both phases reproduce the same config hashes and canonical bytes without a CLI candidate override.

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

Historical checkpoint entries use explicit checkpoint IDs and `allow_checkpoint_fallback: false`. Tasks 6 and 7 initially commit structural config templates that formal execution rejects while `candidate_binding` is unresolved. Task 10 pre-finalizer opens the immutable bundle, atomically materializes the final baseline/evaluation/selection bytes with exact checkpoint ID/SHA-256 and `allow_checkpoint_fallback: false`, writes their tracked config-lock, and commits all four before staging. Staging and authority accept no `--expected-checkpoint-id` or fallback override; the config's candidate binding must equal the verified bundle.

- [ ] **Step 3: Write RED tests that prove test isolation**

Selection-phase tests must:

- fail if a physical full-pack comparison, test path, test metric, `overall_test`, per-clip test metric or a test-tagged slice reaches evaluator/selector-facing canonical output;
- require `artifact_kind: val_only_selection_view`, reject any embedded `selection_pack_view_sha256`, recompute the exact file digest against `--comparison-control-record`, and prove full-comparison SHA is lineage-only rather than a source of selectable fields;
- use a file-open sentinel to prove the real test JSONL is never opened;
- fail on skipped/missing/non-finite, child exit/report mismatch, checkpoint/data/split/input-provenance hash mismatch or sample count drift;
- include KITTI baseline, `target_domain_v1_20260624`, `public_v2_bytetrack_20260710`, the new candidate and constant velocity on the same val bytes;
- report ADE/FDE, velocity L1, point RMSE, car/person val slices and fixed val scene slices.

Scene membership comes only from hashed manifest `scene_tags` and val session IDs. `night`, `low_light` and `crowded` are direct tags; `mixed_traffic` is the fixed derived predicate `pedestrian in scene_tags AND vehicle in scene_tags`, never an evaluator-provided tag. Report `slice_membership_sha256`, `unique_sample_count`, `slice_assignment_count`, `duplicate_assignment_count`, duplicate groups, a symmetric slice-overlap matrix and each sample/session's slice membership. Explicitly disclose that current val `night == low_light` for `mixkit_42039_night_traffic_car_view`, and that `crowded` overlaps derived `mixed_traffic`; these are not independent evidence. Never sum overlapping slice counts as if independent.

Matched-retention uses target retention `0.80`, tolerance `0.01`, the same val samples and deterministic tie handling. Self-calibrated thresholds are disclosed but never used for candidate choice.

- [ ] **Step 4: Define final test access and regression semantics**

`--phase final-test` requires a frozen `candidate_selected` decision whose candidate/evaluation/provenance/config/view hashes match the run and a run-local parent-issued `test_access_grant.json`. The evaluation child is forbidden from writing outside its component and never creates the global ledger. Task 9 owns the parent control-plane implementation: its authority parent calls fixed-target `reserve_test_access`, creates the run-local grant, launches one child that loads the test rows once and derives both the data-quality audit and model regression report, then calls authenticated `finalize_test_access` with both hashes plus terminal child status before releasing the retained lock. A crashed/failed attempt remains reserved or terminal-consumed and cannot be retried; prior split construction and byte/hash/schema verification never open test rows and are not counted as the granted supervised access.

The final child first writes `final_test_data_audit.json` containing the deferred test class/session distribution, short-track ratio, velocity-jump, ID-switch proxy, per-clip numeric differences and structural cross-checks, then writes the model regression report over the identical in-memory row set; both bind to the same split hash/grant and are indivisible required evidence. The report uses the historical test sessions only as regression, states that the clips also appear in serving configs, and cannot claim sealed holdout/generalization. It applies the same fixed membership derivation and discloses that test `night == low_light` for `mixkit_2026_dark_tunnel`, while `crowded` overlaps derived `mixed_traffic` for `mixkit_4442_times_square_sunny`; membership hash and overlap matrix remain mandatory. Pre-registered regression gates may produce `candidate_release_blocked_after_frozen_test`; they cannot produce a different selected candidate or threshold. A subsequent candidate cycle requires a new never-observed holdout manifest and split hash.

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
- Consumes: same-run canonical `selection_pack_view.json`, external comparison control record, candidate bundle and val-only selection evaluation. It never accepts the physical full-pack comparison path or payload.
- Produces: canonical `selection_decision.json` with `candidate_selected` or `candidate_rejected_m2_blocked`.

- [ ] **Step 1: Encode only predeclared val rules**

The selector applies all of these and no test rule:

1. candidate val FDE is better than constant velocity on the identical val bytes;
2. candidate val FDE is no more than 2% worse than the historical ByteTrack candidate's same-split val FDE;
3. car/person val slices each have at least 20 valid predictions;
4. each predeclared val scene slice (`night`, `low_light`, `crowded`, `mixed_traffic`) has at least 20 valid predictions and no more than 10% FDE regression versus the historical candidate;
5. all outputs are finite and the checkpoint fully loads;
6. at matched retention 0.80±0.01, candidate kept-sample val FDE is no more than 2% worse than the historical candidate;
7. missing/duplicate candidate, fallback, altered slice membership, skipped evidence or hash mismatch rejects M2;
8. artifact kind other than `val_only_selection_view`, any full-comparison/test/per-clip test field, or any attempt to open the full comparison/test split rejects before evaluating a candidate.

Overlapping scene slices are evaluated individually and disclosed with `slice_membership_sha256`, duplicate groups and the overlap matrix; they are never averaged into an inflated aggregate. Selector recomputes the fixed `mixed_traffic` predicate and membership hash rather than trusting evaluator labels.

- [ ] **Step 2: Bind the decision to lineage**

The selector requires both `--selection-pack-view` and `--comparison-control-record`, supports paired `--run-id`/`--output-root` and exclusively owns `<output_root>/<run_id>/selection/`. It rejects a view self-hash, recomputes file SHA-256 from on-disk bytes and matches the external control record. Canonical decision then includes candidate checkpoint ID/SHA-256, `input_provenance_sha256`, external candidate bundle SHA-256, external `selection_pack_view_sha256`, its lineage-only `source_pack_comparison_sha256`, `evaluation_manifest_sha256`, raw/effective selection config SHA-256 and selector source SHA-256. It contains no test keys. The selector verifies but never opens the full comparison named by the lineage hash. The run envelope adds `run_id`, UTC times, git revision, raw argv and physical output path but does not alter `selection_decision_sha256`.

- [ ] **Step 3: Write RED tests**

Cover every rule and transition, a forbidden view self-hash field, missing/wrong external control-record digest, one-byte view tampering, forged valid 64-hex hashes, a valid evaluation from a different data manifest, a valid provenance from a different checkpoint, direct full-pack comparison input, `artifact_kind: full_pack_comparison`, test/per-clip test fields injected into otherwise-valid val evidence, duplicate candidates and all non-finite/missing/skipped cases. Selector tests use open sentinels and must fail before opening either the full comparison or test split.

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
  pack_comparison_sha256: 64-hex
  selection_pack_view_sha256: 64-hex
  candidate_bundle_sha256: 64-hex
  input_provenance_sha256: 64-hex
  evaluation_manifest_sha256: 64-hex
  selection_decision_sha256: 64-hex
```

It also pins checkpoint, data manifest, merged samples and split manifest hashes; tracker adapter, Ultralytics and lap contracts; model/data/coordinate contracts; candidate lifecycle; exact candidate-config-lock and logical artifact paths. `candidate_bundle_sha256` is the external `candidate_bundle_digest_v1`, not a manifest/directory self-hash; it must recompute from the run-local sealed envelope's fixed preimage and match the parent-published content-addressed directory name/index. The original three required provenance/evaluation/decision hashes remain structural rather than free-form metadata; full comparison and externally digested val-only view extend the same lineage without making full-report fields selectable.

Audit opens the referenced checkpoint, parent-published candidate bundle/envelope, provenance, full comparison/control record, selection view, evaluation and decision objects; it recomputes every file/digest preimage before cross-references. It proves the bundle digest is externally materializable, the view has no self-hash and matches its control record, the view is val-only, and lineage binds to the full comparison without using its test fields. Add legal-but-wrong counterexamples in which every file and 64-hex hash is individually valid but bundle/provenance belongs to candidate A, view/control/evaluation to manifest B, or decision to candidate C; each must fail `lineage_mismatch`.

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
- Modify: `src/prediction/idsafe_control_plane.py`
- Modify: `tests/test_idsafe_control_plane.py`
- Modify: `scripts/smoke_test_pipeline.py`
- Modify: `scripts/health_check.py`
- Modify: `scripts/generate_acceptance_report.py`
- Create: `tests/test_smoke_test_pipeline.py`
- Modify: `tests/test_health_check.py`
- Modify: `tests/test_acceptance_report.py`

**Interfaces:**
- Consumes: release profile plus immutable pack/split/candidate inputs.
- Produces: one exclusive `outputs/acceptance_runs/<run_id>/` with run-local smoke/health artifacts and a terminal `run_manifest.json`; authority parent alone manages the one allowlisted final-test ledger outside that root through a fixed resolver and non-idempotent reservation/finalization API.

- [ ] **Step 1: Write the required child order**

Task 9 extends `IdsafeControlPlane` with `resolve_test_access_ledger(test_split_sha256)`, which accepts only exact lowercase 64-hex and internally resolves exactly `outputs/idsafe_test_evaluation_access/<test_split_sha256>.json`; no caller or CLI supplies a target/root. `reserve_test_access(test_split_sha256, run_id, selection_decision_sha256)` acquires the per-key cross-process lock, refuses any pre-existing ledger with `test_already_accessed` even when bytes would be identical, exclusive-creates canonical `reserved` bytes with a unique reservation nonce, and returns a parent-only `TestAccessReservation` capability that retains the lock. This API is deliberately non-idempotent and never shares comparison/candidate publication no-op behavior.

`finalize_test_access(reservation, terminal_payload)` requires the live capability, same nonce/test hash/run ID/frozen decision and current reserved bytes, then atomically replaces them with one terminal `consumed_pass` or `consumed_failed` record before releasing the lock. The child receives only a run-local grant, never the global capability/path. Child failure is finalized as consumed; parent crash may leave `reserved`, but reservation or terminal records are never deleted and every later reserve still fails `test_already_accessed`.

The orchestrator creates the run root with exclusive semantics and executes sequentially:

1. clean-revision preflight and environment capture, including Python/Torch/NumPy/Ultralytics/lap; record starting HEAD and empty dirty-content hash;
2. physical full-pack structural comparison (train/val derived statistics; old test count only from the tracked legacy inventory lock; new test count only from the schema-v2 data-manifest-to-split-manifest chain), independent canonical val-only selection view, plus `split_motion_samples.py --verify-existing --run-id $runId --output-root $outputRoot`, producing `formal_split_audit/split_audit.json` from the published split without rewriting or parsing test rows. Both comparison and split audit recompute test SHA-256/size only through fixed-positive-size binary reads, verify the inherited structural count without counting LF, and expose only logical path/hash/size/count/usage/declared schema;
3. complete selection-phase idsafe evaluation from the val-only view: baseline, val overall/class/scene and matched-retention uncertainty, using exact committed candidate-bound config bytes;
4. val-only selector consuming only that view, followed by a frozen selection decision;
5. registry audit against the freshly reproduced evaluation/selection hashes;
6. authority parent calls `reserve_test_access`, writes the returned capability-bound run-local grant, runs one final-test child confined to the run root that emits both deferred `final_test_data_audit.json` and `final_test_regression_report.json` from one row load, then calls `finalize_test_access` with both hashes and pass/fail terminal status before the API releases the lock;
7. three-scenario serving regression;
8. single-stream stability;
9. multi-stream stability;
10. `health_check --profile full --strict --run-id $runId --output-root $outputRoot --no-publish-latest` in consume-current-run mode, running compile/unit and run-local smoke itself while validating rather than re-running steps 5–9;
11. M2 acceptance over the same run;
12. end-of-run check that HEAD equals starting HEAD and the dirty-content hash is still the canonical empty-list hash.

Every child receives the identical `--run-id` and `--output-root`. The parent records full argv, start/end, exit code, stdout/stderr artifact and expected output hash. No child may consume a report whose run ID, current git revision, data/config/view hashes or candidate lineage differs. Child output confinement has no path exception; only the parent-held `IdsafeControlPlane` capability can write normalized allowlisted records. The pre-selection full-pack comparison and formal split audit may open test objects only with their bounded binary digest/copy helper; selector/evaluator-facing children receive no test path and therefore do not even binary-hash test. All test-derived statistics exist only in the post-freeze granted final-test component.

Extend `smoke_test_pipeline.py` and `health_check.py` with paired `--run-id`/`--output-root` plus `--no-publish-latest`. In formal/isolated mode smoke exclusively owns `<output_root>/<run_id>/smoke/`, returns its report path to health, and must not read, write, copy or update `outputs/smoke_tests/latest_frames.jsonl`, `latest_predictions.jsonl`, any fixed diagnostics report or any `latest*` pointer. Health passes the same run pair and no-publish flag to smoke, records the exact run-local report hash under its own component, and fails if smoke reports any path outside the run root. Legacy calls remain compatible only outside formal/isolated mode.

The parent orchestrator also supports `--mode seal-selection-staging`: it opens an existing selection-only run, verifies its `run_context.json` revision/empty dirty-content hash plus required comparison control record/view/evaluation/decision and config hashes, writes immutable `selection_staging_manifest.json` and terminal `run_manifest.json`, and marks the run closed to all later components. Sealing never rewrites a child artifact. Commit B core checks and Task 11 authority must always create different exclusive run IDs/roots rather than append to this Commit A run.

- [ ] **Step 2: Avoid an acceptance hash cycle**

After steps 1–10, write immutable `evidence_manifest.json` containing all pre-acceptance artifacts. Acceptance verifies it and writes its own report. The orchestrator then writes immutable terminal `run_manifest.json` hashing both the evidence manifest and acceptance report. Never modify `evidence_manifest.json` to append its consumer.

- [ ] **Step 3: Write RED tests**

Cover missing full pack comparison, selection view, formal split audit, selection evaluation, scene/uncertainty output, selection, registry audit, final test data audit, final test regression report, serving, either stability report, health or acceptance; mixed run IDs; stale git revision; dirty content; output outside run root; reused run directory; fixed/latest report substitution; child exit 0 with missing report; skipped/non-finite; forged canonical hash; and acceptance returning success for `needs_attention`.

RED tests additionally prove all of the following before implementation:

- any child write outside `<output_root>/<run_id>/<component>/` fails, while the parent control-plane capability can publish only the exact comparison index, content-addressed candidate bundle, candidate index and final-test ledger allowlist targets;
- isolated smoke with paired run arguments writes only its run-local component; sentinels prove legacy `outputs/smoke_tests/latest_*` bytes and mtimes remain unchanged, and health forwards/validates the same run-local paths;
- selection staging seal succeeds only on the clean Commit A revision, rejects a dirty/revision-mixed child or missing external view digest, and makes every later append fail; separate fixture IDs prove Commit B core and authority cannot reuse that context;
- `resolve_test_access_ledger` rejects uppercase/non-64-hex/path-like keys and always returns the one fixed normalized ledger path; no CLI/API accepts an external ledger target. Concurrent parents serialize on the per-key lock; identical comparison/candidate bundle/index publication remains idempotent, but `reserve_test_access` is explicitly non-idempotent and any pre-existing reserved or terminal ledger makes a second final-test access fail before the child starts;
- only a live matching `TestAccessReservation` can finalize; wrong nonce/hash/run/decision, forged reserved bytes, finalize without reserve, double finalize or releasing the lock before terminal replacement fails closed. A failed child becomes `consumed_failed`; a parent crash may leave `reserved`, and neither state is ever deleted to enable a retry;
- opaque-file sentinels allow comparison and formal split only `open("rb")` plus fixed positive `read(chunk_size)` calls and fail on text mode, unbounded read, iteration, `readline`, `splitlines`, decode, `json.loads`, deserialization or newline counting; selector/evaluator stages receive no test path. The fixture deliberately makes physical test LF count differ from the authoritative manifest count while keeping SHA-256/size and the data-manifest -> split-manifest -> comparison/audit count chain consistent, and every pre-selection artifact must report the inherited count. The granted final-test child alone may decode once and produces both deferred test-data statistics and regression hashes before the parent finalizes the consumed ledger;
- the preflight fixture whose HEAD already contains both `67297da` and `65c7a64` runs read-only ancestry/hash/path/unit/static verification, never invokes `git commit`, and therefore cannot fail with `nothing to commit`;
- performance children are sequential and health consumes existing same-run reports without rerunning final test or serving/stability.

- [ ] **Step 4: Implement, verify and commit**

```powershell
py -3.11 -m unittest tests.test_release_evidence tests.test_idsafe_control_plane tests.test_smoke_test_pipeline tests.test_health_check tests.test_acceptance_report -v
git add scripts/run_release_evidence.py tests/test_release_evidence.py src/prediction/idsafe_control_plane.py tests/test_idsafe_control_plane.py scripts/smoke_test_pipeline.py scripts/health_check.py scripts/generate_acceptance_report.py tests/test_smoke_test_pipeline.py tests/test_health_check.py tests/test_acceptance_report.py
git diff --cached --check
git commit -m "feat: 绑定同一 run 的 M2 发布证据"
```

Expected: fixture run proves every required child is same-run and no output is copied in from a fixed diagnostics path. Control-plane tests prove fixed-path resolution, lock-retaining parent capability, non-idempotent exclusive reserve, authenticated atomic terminal replacement, and permanent consumption after child or parent failure.

---

### Task 10: Freeze byte-stable candidate configs, stage val-only evidence, then finalize registry

**Files:**
- Create: `scripts/materialize_idsafe_candidate_configs.py`
- Create: `tests/test_materialize_idsafe_candidate_configs.py`
- Modify before evidence, then freeze: `configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml`
- Modify before evidence, then freeze: `configs/idsafe_checkpoint_evaluation.yaml`
- Modify before evidence, then freeze: `configs/idsafe_checkpoint_selection.yaml`
- Create before evidence, then freeze: `configs/idsafe_candidate_config_lock.yaml`
- Create in Step 4 / Commit B: `scripts/finalize_idsafe_release_profile.py`
- Create in Step 4 / Commit B: `tests/test_finalize_idsafe_release_profile.py`
- Modify: `configs/checkpoint_registry.yaml`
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
- Consumes: immutable content-addressed candidate bundle, then non-authoritative val-only staging view/evaluation/decision.
- Produces: two clean tracked commits. Commit A freezes candidate-bound baseline/evaluation/selection config bytes plus their lock before evidence. Commit B records staging lineage in registry and creates formal runner/release configs without modifying any Commit A config. No test bytes are read.

- [ ] **Step 1: Write only the candidate-config materializer RED tests**

Before creating `tests/test_materialize_idsafe_candidate_configs.py`, prove Task 9 is committed and the Task 10 start state is clean:

```powershell
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
```

Expected: all commands are empty/success. Do not create `scripts/finalize_idsafe_release_profile.py` or `tests/test_finalize_idsafe_release_profile.py` before Commit A; both belong to Step 4/Commit B.

`materialize_idsafe_candidate_configs.py` must open and verify the immutable bundle rather than trust `candidate_index.json`, replace unresolved structural templates with deterministic final bytes, and write `configs/idsafe_candidate_config_lock.yaml` containing candidate bundle/checkpoint hashes plus raw and canonical effective SHA-256 for all three configs. It sets exact checkpoint ID/SHA-256 and `allow_checkpoint_fallback: false`; no later CLI override is legal.

The materializer RED tests include:

- materialization is deterministic from candidate bundle bytes and transitions `candidate_trained_selection_required` to `candidate_configs_frozen_selection_required`;
- staging and authority fixture runs under different run IDs/output roots record identical raw/effective baseline/evaluation/selection config SHA-256 and reproduce byte-identical selection view/evaluation/decision payloads;
- exact checkpoint ID and no-fallback appear in every appropriate config, while the historical configs remain byte-for-byte unchanged.

```powershell
py -3.11 -m unittest tests.test_materialize_idsafe_candidate_configs -v
```

Expected before implementation: tests fail because config-lock and deterministic materialization do not exist. Preserve this RED output, then implement only the minimal materializer needed by Step 2.

- [ ] **Step 2: Start clean, materialize final candidate-bound configs, test and commit them before evidence**

```powershell
$candidateIndex = Get-Content outputs/idsafe_candidates/candidate_index.json -Raw | ConvertFrom-Json
$candidateBundle = $candidateIndex.candidate_bundle
py -3.11 scripts/materialize_idsafe_candidate_configs.py --candidate-bundle $candidateBundle --baseline-config configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml --evaluation-config configs/idsafe_checkpoint_evaluation.yaml --selection-config configs/idsafe_checkpoint_selection.yaml --config-lock configs/idsafe_candidate_config_lock.yaml
py -3.11 -m unittest tests.test_materialize_idsafe_candidate_configs -v
git diff --check
git add scripts/materialize_idsafe_candidate_configs.py tests/test_materialize_idsafe_candidate_configs.py configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml configs/idsafe_checkpoint_evaluation.yaml configs/idsafe_checkpoint_selection.yaml configs/idsafe_candidate_config_lock.yaml
git diff --cached --check
git commit -m "feat: 冻结 idsafe 候选评估配置"
git status --porcelain=v1 --untracked-files=all
```

Expected: command opens the immutable bundle, candidate binding/no-fallback are final, config-lock hashes match current bytes, Commit A succeeds and porcelain is empty. Neither registry finalizer file exists yet, so no untracked Step 4 test/script can invalidate this clean boundary. No staging artifact existed when these hashes were fixed.

- [ ] **Step 3: Run non-authoritative staging with the exact committed config bytes and val-only view**

```powershell
$stagingHead = (git rev-parse HEAD).Trim()
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
$stagingRunId = "idsafe_selection_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$stagingOutputRoot = "outputs/idsafe_staging"
py -3.11 scripts/materialize_idsafe_candidate_configs.py --candidate-bundle $candidateBundle --baseline-config configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml --evaluation-config configs/idsafe_checkpoint_evaluation.yaml --selection-config configs/idsafe_checkpoint_selection.yaml --config-lock configs/idsafe_candidate_config_lock.yaml --verify-existing
py -3.11 scripts/compare_motion_packs.py --config configs/idsafe_pack_comparison.yaml --run-id $stagingRunId --output-root $stagingOutputRoot --run-owner-mode selection_staging
$selectionView = "$stagingOutputRoot/$stagingRunId/pack_comparison/selection_pack_view.json"
$comparisonControl = "$stagingOutputRoot/$stagingRunId/pack_comparison/control_record.json"
py -3.11 scripts/run_idsafe_checkpoint_evaluation.py --config configs/idsafe_checkpoint_evaluation.yaml --selection-pack-view $selectionView --comparison-control-record $comparisonControl --candidate-bundle $candidateBundle --phase selection --run-id $stagingRunId --output-root $stagingOutputRoot
py -3.11 scripts/select_idsafe_checkpoint.py --config configs/idsafe_checkpoint_selection.yaml --selection-pack-view $selectionView --comparison-control-record $comparisonControl --candidate-bundle $candidateBundle --run-id $stagingRunId --output-root $stagingOutputRoot
py -3.11 scripts/run_release_evidence.py --mode seal-selection-staging --run-id $stagingRunId --output-root $stagingOutputRoot --expected-git-revision $stagingHead --require-clean-source
```

Expected: staging starts and ends on clean Commit A, produces full-pack data audit, external view digest/control record, val evaluation and selection inside one run root, then seals immutable `selection_staging_manifest.json`/`run_manifest.json`. Its `run_context` revision equals `$stagingHead`, dirty-content hash is canonical empty, and any later child append fails. It creates no global index, test ledger or test report. Artifacts record exact config-lock SHA values; no candidate/fallback CLI override exists. If selection rejects, M2 remains blocked and no registry/profile is created.

- [ ] **Step 4: Finalize registry and new runner configs without touching frozen configs**

Only now create `tests/test_finalize_idsafe_release_profile.py`. Its RED fixtures require that registry finalizer write-spies fail on any attempt to modify frozen/hashed configs, altered config-lock bytes fail before registry/runner writes, valid but cross-lineage full comparison/view/evaluation/decision objects fail, physical full-report test fields never become selector evidence, and existing runner/profile targets are refused.

```powershell
py -3.11 -m unittest tests.test_finalize_idsafe_release_profile -v
```

Expected: RED because `scripts/finalize_idsafe_release_profile.py` does not exist. Create that script now: it may modify only `configs/checkpoint_registry.yaml` and create the not-yet-existing serving/stream/multistream/release configs below explicit `--config-root`. It opens config-lock and all three Commit A configs read-only, verifies their bytes before and after finalization, and has no write path for baseline/evaluation/selection/config-lock files. Then rerun both modules to GREEN and use the finalizer on staging artifacts:

```powershell
py -3.11 -m unittest tests.test_materialize_idsafe_candidate_configs tests.test_finalize_idsafe_release_profile -v
$packComparison = "$stagingOutputRoot/$stagingRunId/pack_comparison/pack_comparison.json"
$selectionEval = "$stagingOutputRoot/$stagingRunId/idsafe_evaluation/selection_evaluation_manifest.json"
$selectionDecision = "$stagingOutputRoot/$stagingRunId/selection/selection_decision.json"
py -3.11 scripts/finalize_idsafe_release_profile.py --candidate-bundle $candidateBundle --pack-comparison $packComparison --selection-pack-view $selectionView --selection-evaluation $selectionEval --selection-decision $selectionDecision --candidate-config-lock configs/idsafe_candidate_config_lock.yaml --registry configs/checkpoint_registry.yaml --config-root configs --release-profile configs/release_profile_idsafe_v2.yaml
py -3.11 scripts/materialize_idsafe_candidate_configs.py --candidate-bundle $candidateBundle --baseline-config configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml --evaluation-config configs/idsafe_checkpoint_evaluation.yaml --selection-config configs/idsafe_checkpoint_selection.yaml --config-lock configs/idsafe_candidate_config_lock.yaml --verify-existing
git diff --exit-code -- configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml configs/idsafe_checkpoint_evaluation.yaml configs/idsafe_checkpoint_selection.yaml configs/idsafe_candidate_config_lock.yaml
```

Expected: registry stores exact `pack_comparison_sha256`, `selection_pack_view_sha256`, `input_provenance_sha256`, `evaluation_manifest_sha256` and `selection_decision_sha256`; new profile/runners pin the same checkpoint ID with fallback false. The final two commands prove the staging-hashed configs are byte-stable.

- [ ] **Step 5: Update docs before the authoritative run**

Document the exact IDs/hashes now present in finalized registry/runner configs, old/new version matrix, full-report-versus-val-view boundary, val-only selection policy, test regression contamination, parent-held one-access rule, overlapping-slice disclosure, Python/constraint contract, pixel-domain/non-safety limitation and the fact that authoritative status comes only from `run_manifest.json`. Do not embed unrun final-test metrics or claim M2 complete.

- [ ] **Step 6: Run tracked tests and create Commit B without restaging frozen configs**

```powershell
py -3.11 -m unittest discover tests
git diff --check
git add scripts/finalize_idsafe_release_profile.py tests/test_finalize_idsafe_release_profile.py configs/checkpoint_registry.yaml configs/serving_regression_public_v2_bytetrack_idsafe_v2.yaml configs/stream_stability_public_v2_bytetrack_idsafe_v2.yaml configs/multistream_stability_public_v2_bytetrack_idsafe_v2.yaml configs/release_profile_idsafe_v2.yaml configs/README.md README.md docs/STATUS.md docs/TESTING.md docs/CHECKPOINT_MATRIX.md docs/HANDOFF.md
git diff --cached --check
git commit -m "feat: 完成 idsafe registry 与正式 runner 闭环"
$authorityHead = (git rev-parse HEAD).Trim()
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
$coreRunId = "idsafe_core_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$coreOutputRoot = "outputs/idsafe_preflight"
py -3.11 scripts/health_check.py --profile core --run-id $coreRunId --output-root $coreOutputRoot --expected-git-revision $authorityHead --require-clean-source --no-publish-latest
```

Expected: unit tests pass before Commit B. Commit B contains only registry finalizer, registry/new runner configs and docs; the three candidate-bound configs plus config-lock remain unchanged from Commit A. Only after Commit B is clean does isolated core health start a fresh `$coreOutputRoot/$coreRunId/` bound to `$authorityHead`; it never appends to the already sealed `$stagingOutputRoot/$stagingRunId/`, and health/smoke do not mutate any legacy health, fixed diagnostics or `outputs/smoke_tests/latest_*` artifact. Generated datasets, checkpoints, staging outputs and evidence remain ignored.

- [ ] **Step 7: Prove the authority revision and config lineage are clean**

```powershell
py -3.11 scripts/materialize_idsafe_candidate_configs.py --candidate-bundle $candidateBundle --baseline-config configs/baseline_comparison_public_v2_bytetrack_idsafe_v2.yaml --evaluation-config configs/idsafe_checkpoint_evaluation.yaml --selection-config configs/idsafe_checkpoint_selection.yaml --config-lock configs/idsafe_candidate_config_lock.yaml --verify-existing
git diff --exit-code
git diff --cached --exit-code
git status --porcelain=v1 --untracked-files=all
git rev-parse HEAD
```

Expected: config-lock verification passes and porcelain is empty at Task 10 start, after Commit A, before staging, after Commit B and immediately before Task 11. Any tracked or untracked non-ignored change blocks authority; do not run authority and then commit a correction.

---

### Task 11: Run the single authoritative M2 evidence cycle

**Files:**
- Generate only: `outputs/acceptance_runs/<run_id>/`
- Parent control-plane generate only: `outputs/idsafe_test_evaluation_access/<test_split_sha256>.json`
- Modify tracked files: none

**Interfaces:**
- Consumes: the clean Task 10 revision and exact finalized release profile.
- Produces: one same-run evidence manifest, M2 acceptance report and terminal run manifest.

- [ ] **Step 1: Execute the only real final-test access**

```powershell
$runId = "m2_idsafe_{0}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
py -3.11 scripts/run_release_evidence.py --release-profile configs/release_profile_idsafe_v2.yaml --profile full --strict --acceptance-scope m2 --device auto --run-id $runId --output-root outputs/acceptance_runs --require-clean-source
```

Expected order is exactly Task 9. Every child writes only below `outputs/acceptance_runs/$runId/<component>/`. The selection decision is frozen before authority parent calls Task 9's fixed-target `reserve_test_access`; final-test child receives only the run-local grant and never writes the ledger, and the parent alone calls `finalize_test_access`. Registry audit is written to `outputs/acceptance_runs/$runId/checkpoint_registry/`, never the legacy global diagnostics path. Comparison/candidate indexes are read-only during authority and are not republished.

- [ ] **Step 2: Inspect the terminal evidence without changing tracked files**

```powershell
$runRoot = "outputs/acceptance_runs/$runId"
Get-Content "$runRoot/evidence_manifest.json" -Raw | ConvertFrom-Json | Select-Object run_id,git_revision,status
Get-Content "$runRoot/acceptance/acceptance_report.json" -Raw | ConvertFrom-Json | Select-Object status,scope
Get-Content "$runRoot/run_manifest.json" -Raw | ConvertFrom-Json | Select-Object run_id,status,evidence_manifest_sha256,acceptance_report_sha256
$testLedger = Get-ChildItem outputs/idsafe_test_evaluation_access -Filter *.json | Where-Object { (Get-Content $_.FullName -Raw | ConvertFrom-Json).run_id -eq $runId }
if (@($testLedger).Count -ne 1) { throw "expected exactly one terminal test ledger for $runId" }
Get-Content $testLedger.FullName -Raw | ConvertFrom-Json | Select-Object run_id,status,selection_decision_sha256
git status --porcelain=v1 --untracked-files=all
```

Expected: all three run IDs and git revisions agree; every required child is pass with no skip; the single parent ledger is terminal and points to the frozen decision; acceptance scope is `m2`; manual review remains separately disclosed; tracked porcelain remains empty. A second authority command against the same test split must fail `test_already_accessed` before starting any final-test child.

- [ ] **Step 3: Apply the no-retune rule**

If final test regression or any post-selection runtime gate fails, retain the frozen decision and mark `candidate_release_blocked_after_frozen_test`. Do not rerun test, edit a threshold, overwrite the run or select another candidate against these sessions. Any candidate change starts a new plan cycle with a new never-observed holdout manifest.

- [ ] **Step 4: Stop with evidence, not a post-evidence commit**

The authoritative `run_manifest.json` is the M2 result. Do not update README, registry, configs or this plan after the run. If a tracked correction is unavoidable, the current authority becomes non-authoritative; because test has already been accessed, a changed candidate requires a new holdout rather than replaying the old test.

---

## Plan Self-Review Checklist

- **No test leakage:** Task 3 branches into formal mode before every legacy row reader/summarizer, allocates from per-clip manifest objects, and permits test only through bounded binary hash/copy; test count flows from data manifest to split manifest and later structural audits rather than physical line counting. Task 5 keeps training blind to test; Tasks 6 and 7 enforce an independently hashed val-only selection view and reject full-report/test fields. Task 11's granted final-test child is the first and only test-row decode/iteration after selection freeze and emits both deferred data audit and regression evidence under one consumed ledger.
- **Legacy opacity:** Task 4 binds the exact historical recipe, safe `legacy_unbound` tracker projection, aggregate objects and ten explicit old pack-local frames records to tracked `idsafe_legacy_inventory_lock.yaml`. Each old frame is bounded-binary equal to schema-v2 `clips[].source_frames`, never canonical `clips[].frames`; old pack/split manifests and old test split remain raw-byte opaque, while all per-clip samples/diagnostics are never opened. Only the locked aggregate train/val splits may be parsed.
- **Regression disclosure:** historical test-serving clips are always `regression_not_sealed_holdout`; a test-driven candidate change requires a new holdout.
- **Same-run proof:** Task 9 includes structural full-pack audit, val-only selection view, split audit, idsafe evaluation, selection, registry, one-grant final-test data audit/regression pair, serving, both stability gates, health and acceptance; every child receives the same `run_id/output_root` and writes only its component.
- **Immutable lineage:** pack and split publish once; training child seals a run-local bundle and parent atomically publishes identical bytes to the allowlisted content-addressed root. Candidate bundle/full comparison/view/evaluation/selection hashes are reproduced or cross-validated in authority and matched to registry rather than copied from an old manifest.
- **Training provenance:** git revision/dirty content hash, Python/Torch/key dependency versions, raw CLI, raw config hash, canonical effective config and reinit semantics are mandatory.
- **State consistency:** Task 4 emits `data_changed_retrain_required` or `equivalent_unbound_retrain_required` as an initial state with one allowed next state, never a null/genesis pseudo-transition. Task 5 records the first real transition to `candidate_trained_selection_required`, which then feeds `candidate_configs_frozen_selection_required` before selection; there is no post-test reselection transition.
- **Registry closure:** full comparison/view plus `input_provenance_sha256`, `evaluation_manifest_sha256` and `selection_decision_sha256` are structural and cross-validated; valid-but-mismatched counterexamples are tested.
- **No fallback:** new profile and every formal runner config pin one expected checkpoint ID and set fallback false.
- **Atomic logical paths:** staging paths never enter canonical manifests; pack/split publication refuses overwrite and uses pack-relative logical paths.
- **Formal split authority:** hashed data-manifest usage and per-clip object declarations are authoritative; pack config SHA/content is an independent cross-check. Test row count is inherited through the manifest chain and never derived from physical bytes.
- **Byte-stable configs:** Task 10 Commit A freezes candidate-bound config bytes before staging; registry finalizer cannot modify them; authority verifies the same raw/effective config SHA-256 before execution.
- **Parent-only control plane:** formal children never leave run root and no publisher accepts an arbitrary target. Task 4 parent publication can update only the internally fixed comparison index; Task 5 adds fixed content-addressed candidate bundle/index publication; Task 9 owns the fixed ledger resolver plus lock-retaining, non-idempotent `reserve_test_access`/authenticated atomic `finalize_test_access` API. Same bundle/index bytes are idempotent, but every reserved or terminal test ledger permanently blocks a second access.
- **Isolated smoke:** formal/isolated health forwards the shared run pair to smoke; smoke/health artifacts remain run-local and never mutate legacy `outputs/smoke_tests/latest_*` or fixed diagnostics.
- **Clean authority:** Task 0 verifies already-completed M1 without a commit; Task 10 has an explicit clean Commit A/staging/Commit B sequence; Task 11 runs authority on the final clean revision and makes no later tracked commit.
- **Independent audit output:** registry audit is a child artifact inside the M2 run directory.
- **Dependency and slice disclosure:** CPython 3.11 plus `constraints/idsafe_v2.txt` pins Ultralytics 8.4.37 and lap 0.5.13 while historical requirements retain floor 0.5.12; fixed `mixed_traffic` derivation, membership hash, duplicate groups and overlap matrix are explicit.
- **Historical immutability:** old data, configs, profiles, checkpoints and reports are neither modified nor overwritten; the tracked legacy inventory lock verifies their exact raw bytes without importing old test summaries into new evidence.
