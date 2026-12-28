# FlexED 离线开发汇总

**已有数据还不能证明稳定领先。** 这次只做离线复核，未调用新模型或使用实体设备。

- [七类离线对照](FLEXED_V8_OFFLINE_RESULTS.md)采用历史任务开场和受控相机。FlexED 平均 56.23 秒，SRDrone 适配为 57.13 秒，TypeFly 适配为 62.50 秒。给 SRDrone 相同的回程复查机会后为 55.06 秒。
- [原 24 类指令](FLEXED_V8_OBLIGATION_RESULTS.md)中 23 类能在受控条件下运行。两批平均用时分别减少约 4.3%。主要收益来自等回复时先做已获准且一定要做的工作。与同样能提前行动的固定顺序对照接近。未支持项仍计入完整分母。
- [历史四方开发记录](FLEXED_V8_TASK_SPAN.md)不能当作新算法的实测。按组和按类加权时，FlexED 相对原版 GPT 的用时排名会反转。不同方法之间的完成差距需要和共同成功时的速度分别报告。

[完整行程检查](../scripts/flexed_v8_route_budget.py)适用于四个检查点的静态事件模型，在开始前检查可能的后续工作、补问和中断后返回。计时上界不代表实际飞行时间。授权不足时，预算充足也不能提前取证。

在仓库根目录运行下列命令，使用完全合成的输入核对边界。

~~~sh
python3 -m unittest discover -s tests -p test_flexed_v8_route_budget.py
~~~
