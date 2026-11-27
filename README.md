# 本地文件批量推理作业系统

面向本地小模型的批量推理作业框架，纯 Python 标准库实现，无第三方依赖。

## 要解决的问题与对应保证

| 需求 | 实现方式 |
| --- | --- |
| 每条输入有稳定标识 | 记录 ID = `r<原始行号>-<sha256(行号+内容哈希)[:16]>`，纯内容寻址，重复解析结果一致（`batchjob/ids.py`） |
| 晚到分片不能覆盖已完成结果 | 结果以 `os.link(O_EXCL)` 硬链接原子发布，正式文件存在即拒绝改写；运行时先 `flock` 认领、拿锁后双检（`batchjob/store.py`） |
| 重启只重跑未落盘/校验失败记录 | 启动即扫描：7 项校验通过的跳过，损坏文件移入 `quarantine/` 并附原因，仅补跑缺失与隔离记录（`store.scan` + `runner.run_job`） |
| 两种分片方式 | `range`（连续切片）与 `hash`（`sha256(record_id) % N`），计划在 manifest 中固化；同世代两个兄弟作业，合并时逐记录交叉校验 |
| 页面查看缺项、合并状态、抽查输出 | `python -m batchjob.cli web`，按分片展示缺项、按世代展示合并状态、点击记录查看输入/输出/隔离现场，5 秒自动刷新 |
| 输入文件会被替换 | 创建时把输入快照（含 fsync）固化进作业目录，之后只依赖快照与 manifest |
| 模型可在恢复前切换 | 每次运行先做漂移检测；模型身份不匹配直接拦截，`--lock-old` 也无法用于模型漂移 |
| 锁定旧版本 vs 新开作业必须显式 | 输入漂移时默认拒绝运行：`--lock-old` 按快照完成旧世代；或 `create` 新开世代，二选一，系统不替用户猜 |
| 两代模型结果不能拼成一份 | 世代 ID = `sha256(输入快照哈希, 模型ID, 模型版本)`，不同世代是不同作业目录；合并只读本世代结果，跨世代比较直接抛错 |

## 目录布局

```
<store>/jobs/<job_id>/
├── manifest.json        # 不可变身份（输入哈希、模型、记录目录、分片计划）+ 可变状态
├── input.snapshot       # 创建时的输入快照
├── results/<rid>.json   # 一条记录一个结果文件，原子发布
├── results/.lock/       # flock 占位锁，进程死亡由内核自动释放
├── quarantine/          # 校验失败的结果与 .reason 现场
├── merged.jsonl         # 完整后才允许生成的合并导出
└── runner.log           # 后台运行日志
```

## 快速开始

```bash
# 1. 创建世代（默认 range + hash 两个作业，各 4 分片）
python -m batchjob.cli --store ./store create \
  --input ./data.txt --model stub-v1 --schemes range,hash --shards 4

# 2. 运行 / 恢复（可反复执行，已完成记录自动跳过）
python -m batchjob.cli --store ./store run job-range-gen-xxxx --model stub-v1
python -m batchjob.cli --store ./store run job-hash-gen-xxxx  --model stub-v1

# 3. 查看缺项与漂移
python -m batchjob.cli --store ./store status job-range-gen-xxxx

# 4. 合并，并对两种分片做逐记录交叉校验
python -m batchjob.cli --store ./store merge job-range-gen-xxxx --with job-hash-gen-xxxx

# 5. 网页控制台
python -m batchjob.cli --store ./store web --port 8765
```

输入支持纯文本（每行一条）与 `.jsonl`（每行一个 JSON 对象，自动从
`text/input/prompt/content` 字段取模型输入，原始 payload 保留并随导出回传）。

## 漂移处理流程

```
源输入被替换 / 模型被切换
        │
        ▼
  run 时漂移检测（detect_drift）
        │
        ├─ 模型变了或旧模型不可用 → 拒绝运行
        │     唯一出路：用新模型 create，生成新世代（结果与旧世代物理隔离）
        │
        └─ 仅输入变了 → 默认拒绝，要求显式选择：
              ├─ --lock-old：按快照与原模型完成旧世代，已完成结果一条不动
              └─ create：新输入产生新世代，两代导出各自独立，禁止互相拼合
```

## 接入真实本地模型

内置 `stub-v1` / `stub-v2` 两个确定性离线模型用于演示与测试。
本机运行 Ollama 时可直接使用：

```bash
python -m batchjob.cli --store ./store create --input data.txt --model ollama:qwen2.5:0.5b
```

模型版本取自 Ollama 返回的权重 digest，权重更新 → digest 变 → 自动成为新世代。
其他后端实现 `batchjob.model.ModelBackend` 协议后用 `register_backend` 注册即可。

## 测试

```bash
python -m unittest discover -s tests -v
```

10 个用例覆盖：标识稳定性、双分片等价划分、完整运行与交叉校验、
崩溃恢复（损坏隔离 + tmp 残留 + 只补缺项）、晚到分片防覆盖、
锁互斥、输入替换的显式策略、模型切换的世代隔离与跨世代合并拒绝、
重复创建拒绝、JSONL payload 往返。
