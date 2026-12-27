# 用离线完整任务缩短开发迭代

日常改动先用同一条命令筛查，再在原位置扩展到完整范围。新的候选只计算自己的完整任务。复用三个完全匹配的离线参照，包括本次派发的部署版本、SRDrone 行为树和 TypeFly 程序。不同的权限、相机、历史或程序版本都不能接续旧记录。

## 一次迭代

以下命令在有本机 V8 历史的仿真环境执行。默认使用经验口径。这里显式选用不准抵消未经核实后续的保守口径。使用一个新的本地名称开始，沿用名称可以继续，不会重跑已经记账的位置。

```sh
export PYTHONPATH=tests:bridge:research/attack_learning:.
python3 -m scripts.flexed_v8_mission_lab candidate01 --candidate independent --workers 3
python3 -m scripts.flexed_v8_mission_lab candidate01 --candidate independent --workers 3 --full
```

[入口](../scripts/flexed_v8_mission_lab.py)从三批开场共 16 份现实任务委托取得相同的开场程序、权限和受理规则。每个任务在五档时钟下各取两个事前固定的边界条件，先跑 160 个位置。全量为 490 + 490 + 160，共 1,140 个条件。部分范围不作论文结论。全量包含短测，不能把两次样本数相加。每个位置先记临时文件，完整序列再按版本、顺序和记录摘要链核验。中断时用同样命令继续。可以用 `--stop-after 7` 检查断点，参数只限制新仿真条数。两种批次都不会派发真实请求。

无原图、无模型凭证的公开环境可以核对已公开的汇总与控制检查。第一行展示的是[之前已经归档的经验版](FLEXED_V8_PROGRAM_RESULTS.md)，不启动模拟器。

```sh
export PYTHONPATH=tests:bridge:research/attack_learning:.
python3 -m scripts.flexed_v8_mission_lab --published
python3 -m unittest test_flexed_v8_mission_lab test_flexed_v8_mission_archive test_flexed_v8_common_programs
```

## 实际吞吐和边界

[运行记录](FLEXED_V8_QUICK_HISTORY.csv)包括读入历史、核对版本、执行和生成表格。三进程的保守版本如下。

|操作|原有轨迹|新跑完整任务|耗时|
|---|---:|---:|---:|
|短测|0|160|7.38 秒|
|扩到完整条件|160|980|19.31 秒|
|再次核验完整条件|1,140|0|5.60 秒|

此前第一版在 7 条后暂停，重新运行补齐 153 条。首次汇总把内存元组与磁盘列表直接比较，验收程序终止。已保留现场，重新读取 160 条计算汇总时新增仿真为零。已修正为所有批次统一读回原始事件。表中是修复后的另一组，两段合计 26.70 秒。此前完成的其他同类实验保留，不能把这里的再验证当作额外的独立任务。

[短测](FLEXED_V8_QUICK_SCREEN.csv)与[完整验证](FLEXED_V8_QUICK_FULL.csv)按同一程序每份委托逐一比较。在本批 16 份开场上，相对 SRDrone 的快慢方向一致 16 份，对 TypeFly 一致 15 份。库存并列最多的一份例外中，短测比 TypeFly 慢 0.09 秒，完整平均快 3.49 秒。此处的一致性不代表独立预测，也不能替代完整验证。全量保留三批中所有 5、10、2 次计算时限回退。

控制器只接收自己可见的已经到达的事实、动作状态与时钟。开场后由受控相机生成现场判读，不用历史答案代替新观察。所有方法仍须逐项受理、核实来源、到达终态。这里的耗时为本机批量模拟实验耗时，真实在线四方任务仍以[首次派发的全部结果](FLEXED_V8_MISSION_RESULTS.md)为准。
