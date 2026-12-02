# L2-02 冻结抽书 Cell

`cell.py` 是已在原生仿真中运行的完整快照。将文件作为一个 Python Cell 交给 PyRUA-Lean V0 执行。运行环境提供 `robo`、`np` 和 `math`。Cell 用当前总览 RGB-D 计算两臂的抓取和接近位姿，右臂支撑上层书，左臂分段抽出中层书。默认流程从原生动作计数为 0 的状态开始。

`prepare.py` 是绑定参数前的控制程序，`parameters.json` 保存已验证的默认参数。`condition.py` 提供交接检查，执行器可用相同参数调用 `condition(robo, parameters)`。运行中的交还只支持第四段抽拉完成后的纠偏起点。

三个新布局均由原生评分器判定成功，整轮 GPT 请求均为 0。后续加大扰动的两个布局均失败，分别停在左臂接近和分段抽拉阶段。

已验证的 `cell.py` SHA-256 为 `2b1ae2e45c17e08cffeda3aaeb698aea4c9a2ed349b85ace8382b294a83daa09`。
