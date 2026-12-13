# FlexED V8 小规模开发验证

## 问题与方法

普通 GPT 仍决定用户要求、观察内容、下一动作和提交。V8 只在已有回复已登记后续工作时考虑改序。取得材料、发送判断和交付有各自的许可。模型没有登记、现场来源失效、相同实体出现冲突、已知范围不闭合或剩余资源不足时，保留原动作。已一次答齐的任务原路提交。

1. 先找出真实可用的改序。核实各项的图像、拍摄时刻、视角和已返回前件。对共享相机、单个推理槽、动作和返程排出共同后续，难例按最影响超限的共同条件细分。罕见结果不能靠低概率排除。同样可见的历史必须做同样的选择。
2. 然后在这些可行后续之间做经验决策。历史样本保留结果与服务时间的关联。正在等待的请求只与仍未结束的历史请求比较。使用任务剩余成本、失败上界和压力情形，不足以支持干预时保留 GPT 延续。一次只派发一个允许的动作段。

对照实现见 [原始控制器适配器](../experiments/flexible_execution/adapters/original_controller.py)、[V8 普通回包适配器](../research/flexed_v8/native.py) 和 [两种文献方法的适配器](../research/flexed_v8/baselines.py)。代码没有微调模型。室内原型只支持固定机位、明确指定视角和有限的布尔前件，旧语言解析器用于拒绝无法核实的改序。只靠规则解析不会启用调度。连续导航、未知整排边界和多次复查没有纳入这批在线结果。

## 外部实现核对

[TypeFly 论文](https://arxiv.org/abs/2312.14950) 的第 5、7 节区分了开始响应和整项完成。这里固定作者的 [MiniSpec 归档版本](https://github.com/typefly/TypeFly/tree/9e2ccd052e63bd80322d4b4090eb173b8ddaea0c)，调用原版 MiniSpecProgram、语句、变量、分支及循环解释代码。平台技能注册表适配为转向、拍照、按指定图片提问、记录条件和提交。流式传输解析已完整到达的物理语句，单个服务槽空闲后才发下一次请求。语法错误或技能失败允许重规划。第一组只流式启动独立转向与拍摄，组合巡检技能会等规划答复完成。第二组也可先执行组合技能中的取图。首个动作时间和完整耗时单独统计。

[SRDrone 论文](https://arxiv.org/abs/2508.15501) 的主要对照机制为全过程评估及分层修正。固定[作者的重建代码](https://github.com/ZXiiiC/SRDrone/tree/91b1126c90ae532bc98f08fad1987f2a8989622f)。使用 BTPlanner、官方 XML 校验、动作状态日志解析、HierarchicalBTReflectorPipeline 和 ExperienceBank。规划提示针对真实可用相机技能适配，树执行器在模拟相机上实现 Sequence、Fallback、Inverter、Repeat 和 RetryUntilSuccessful。用实测姿态、朝向变化、可见记录及动作反馈维护历史。固定机位下用这些测量值检查完成状态、指定终态和未交付工作，省去作者重建软件对自由飞行轨迹的四次语言模型评估。失败且预算足够时，由官方分层分析、节点修正及再生成流程处理。每个任务从独立空库开始，跨任务 MPNet 经验检索没有受测。这里测的是小任务冷启动适配，不能声称复现作者完整训练后结果。

两种对照的原始任务、飞行器、基础模型和感知前端与本实验不同。两者均使用相同的 GPT 判图和实际 RGB，允许在首次规划时顺便回答当前图问题、跨图合问与基于真实记录提交。它们没有裁判标签、提前获得的照片或固定正确路线。原版 GPT 使用校验过的上游循环。common 与 FlexED 共享可选工作提示和报告格式，关闭改序。只有后两者具有相同的普通回复接口。因各方法输出形式不同，服务成本本身也可变化。

## 试验边界

用公开 ProcTHOR 验证房屋作为已见开发场景，用项目既有 AI2-THOR 相机、相同起点、物理转角、附图上限和独立事后裁判。全部对照采用 GPT-6.1 Terra medium，使用已有项目套餐，单次请求不自动重试。无人机硬件未连接。模型输入只有普通指令、当前允许的 RGB、历史记录、时间和实际姿态。原图及分割留在本机。裁判在控制器退出后用每张照片对应的实例分割、36 像素可见性阈值和用户指定方向评分，核对来源摘要、先前实际回执、完整交付及终态。

- 标定和固定图片合问分开结算。旧 max 请求仅用作分层历史及压力情形。对照中所有方法从同一冻结数据背景起步，测试时不读取未来服务时间。
- 第一组使用三个独立视角。第二组使用相反方向、条件许可开关和一步可交付对照。每任务每方法一个位置，顺序轮换。每方法每任务上限 6 次和 300 秒。单次服务 60 秒，另留派发和核验余量。第二组还受整组 66 次派发上限约束。每回合从相同世界重置，仿真器安装、启动、重置和事后评分在任务计时外。完整控制器、首张取图、所有动作、请求、失败和提交在任务计时内。
- 模型等待为已派发服务区间并集扣除与实际动作、取图并集的交集。失败按任务时限计入受限用时，同时报告实际用时。重定价只沿实际完成的动作顺序改变服务时间，不能用作另一条真实轨迹。
- 单机任务不估计飞行能耗。调度的可行性以声明的能力和有界恢复为条件，包括至多一次未知重查。超出支持范围保留失败。离线覆盖和开销不得折算为线上成功率。
- 同房屋、派生任务或同一服务时段不作独立统计样本。这里没有冻结论文方法或开展未见正式检验。不要跨修订合并估计单个算法的总体收益。

## 复核入口

从仓库根目录运行以下命令。输出目录应为新的位置。

~~~bash
python3 -m scripts.flexed_v8_diagnostics --out outputs/v8-quick
python3 -m unittest discover -s tests -p 'test_flexed_v8*.py'
~~~

公开诊断只需 Python 标准库。完整运行时测试会在缺少作者源文件时明确跳过相应适配器检查。要启用两个官方运行时，在本机建立以下两个检出。MiniSpec 解释器使用 Python 3.10 或更新版本。

~~~bash
git clone --filter=blob:none --no-checkout https://github.com/ZXiiiC/SRDrone.git outputs/flexed-v8/references/SRDrone
git -C outputs/flexed-v8/references/SRDrone restore --source=91b1126c90ae532bc98f08fad1987f2a8989622f --worktree -- srdrone evaluator reflector workflow
git clone --branch typefly-archive --depth 1 --filter=blob:none --no-checkout https://github.com/typefly/TypeFly.git outputs/flexed-v8/references/minispec
git -C outputs/flexed-v8/references/minispec restore --source=9e2ccd052e63bd80322d4b4090eb173b8ddaea0c --worktree -- controller/__init__.py controller/abs controller/assets/minispec_syntax.txt controller/assets/tello controller/llm_controller.py controller/llm_planner.py controller/minispec_interpreter.py controller/skillset.py controller/utils.py
FLEXED_PYTHON310="$(command -v python3.12)" python3 -m unittest discover -s tests -p 'test_flexed_v8*.py'
~~~

历史索引和完整线上复核还需要用户持有的授权运行环境、模拟器和本地封存档案。启动新登记前必须核对配置、授权、请求余量和源码指纹。历史冻结目录不能重发。无档案时只运行公开合成诊断。详见 [计时分解](../scripts/flexed_v8_attribution.py) 与 [工作负载校准](../scripts/flexed_v8_profile.py)。
