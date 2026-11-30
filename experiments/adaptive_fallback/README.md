# EvoReuse 自适应切换复测

L2-02 和 L3-01 都先执行冻结前置 Cell，并在适用时调用闭环 Skill。异常时，GPT 在当前仿真中接管。冻结条件通过即可交还控制权。交还被拒时，GPT 可以继续完成原生任务。如果交还后的 Skill 再次失败，系统使用剩余预算进入一次常规在线阶段。每个回合共用同一仿真和动作预算。

- `adaptive_switch_study.py` 登记并启动两个复测。两项均使用开发布局 seed 0、60 次动作和 5,400 秒。历史基线的模型、种子和预算在注册时核查。
- `adaptive_switch_entry.py` 从已发布的同版本父入口生成切换入口。`entrypoint/` 和 `reference/entrypoint/` 分别保存已运行的切换入口和对应父入口。
- `frozen_v2/` 保存两项任务实际使用的前置程序、参数和 Skill 源码。运行时从已登记的原始实验包加载这些源码，并核对原始回执与文件指纹。
- `adaptive_switch_export.py` 只读汇总原生评分、交接和请求遥测，并单独标注历史配置差异。

## 运行环境

原生 V0、PhysLadder、历史基线和登录环境沿用项目根目录的说明。启动脚本应位于 `EvoReuse/outputs/` 下的新实验目录，旁边保留 `evoreuse_cross_l2_02_20261130` 和 `evoreuse_cross_l3_01_20261130` 的原始 `plan.json`、父入口和冻结回执。该程序使用已登记的回合编号，V0 会拒绝覆盖既有记录。

在项目和 V0 相邻的共同父目录中部署。首先核对登记，再使用主机上已配置的模型连接运行复测。

```bash
study="$PWD/EvoReuse/outputs/adaptive_fallback_retest"
mkdir -p "$study"
cp EvoReuse/experiments/adaptive_fallback/*.py "$study/"
export PYTHONPATH="$PWD:$PWD/pyrua_lean/versions/pyrualean-r5-api-v0/src:$PWD/pyrualean-baseline/PyRUA-Lean/src"
python3 "$study/adaptive_switch_study.py" --register-only
python3 "$study/adaptive_switch_study.py"
python3 "$study/adaptive_switch_export.py" "$study"
```
