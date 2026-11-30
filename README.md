# EvoReuse

EvoReuse 在 LLM4Robot-Bench 上研究如何从历史机器人操作提取技能、独立验证，再通过 PyRUA-Lean 的 Python Cell 复用。仓库保存核心实现、离线测试与实验入口。实验输入、冻结技能快照、轨迹和评分存放在各自的实验归档。

| 目录 | 用途 |
| --- | --- |
| `extraction/`、`analysis/` | 证据整理、技能提取和操作瓶颈分析 |
| `skills/`、`retrieval/` | 技能包读写、文本与程序的检索、候选拔帽程序 |
| `verification/`、`evolution/` | 独立场景验证、发布与修订 |
| `runtime/`、`adapters/` | V0 接入、Python Cell、检索和技能执行边界 |
| `experiments/` | 布局登记、启动与配对汇总 |

## 环境

在线运行需要可用的 LLM4Robot-Bench/PhysLadder 环境，以及相邻的 `pyrua_lean/versions/pyrualean-r5-api-v0`。V0 使用官方 PyRUA-Lean 提交 `c6861200bfb190169953d1827260ccf71320eea1`。运行器在启动时核对 V0 发布清单和源文件哈希。Isaac Sim、运动规划环境、SAM3 权重、Codex CLI 及已授权的账户配置由运行主机提供。Setup 应放在包含 EvoReuse 与相邻依赖的共同父目录。模型会话、原生规划、安全检查和评分由 V0 与 Benchmark 处理。

技能包由功能与触发条件说明、`condition.py`、`execute.py`、`verify.py` 和来源证据组成。完整的冻结技能包、场景登记、测试记录和关联数据从实验归档取得。源码中的路径和哈希用于检查加载的是实验登记的版本。

## 运行离线测试

在项目的共同父目录运行以下命令，将 `/path/to/PyRUA-Lean/src` 替换为已有的官方源代码目录。

```bash
PYTHONPATH=".:/path/to/PyRUA-Lean/src" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
  EvoReuse.verification.test_verification EvoReuse.runtime.test_skill_cell \
  EvoReuse.evolution.test_revision EvoReuse.experiments.test_report -v
```

## 实验入口

- `python -m EvoReuse.experiments.study` 登记新的配对试验。`python -m EvoReuse.experiments.launch` 启动已登记的回合。`experiments/report.py` 汇总有效轮、原生成功、模型请求与覆盖。
- `experiments/text_pilot.py` 驱动已有的多任务文本对照。两任务收窄实验的调度记录保存在 `outputs/text_skill_pilot_two_tasks_20261129/dispatch.py`。
- `outputs/nut_text_pair_20261129/study.py` 与同目录的 `entrypoint/` 保留 L3-02 配对实验入口。执行依赖登记计划、筛选后的文本和冻结卡库，由实验归档提供。两臂均使用 V0，同一布局的 B 组在 Prompt 中增加固定文本。
- [自适应切换复测](experiments/adaptive_fallback/README.md) 保存 L2-02 抽书和 L3-01 拧瓶盖的冻结 v2 程序、接管入口与归档审计代码。

公开来源使用各自的许可。上游代码与实验依赖由使用者按相应许可证取得。
