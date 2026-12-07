# 完整联合大脑的校园网录像实传

两条开发录像从首帧播放至最后一帧。工作站预解码两路原始 640×480 RGB，按原始决策时间间隔逐拍播放，保留同一主机时钟上的关节、双指当前力及真实已到达的原生窗口。录像的全部时间值只平移一个固定偏移。每次请求保留原始录制时间、本机源时间和原始文件。帧已有的教师动作、评分用目标数值不发送。

远端使用共享的原始图文前缀和 B 历史编码，现场生成 50×6 相对角位移、当前抓取概率、当前释放概率和数值目标力。网络输出另保留以源观察角恢复的绝对值。基座和三个读出按阶段三锁定，推理为两步、种子 417，以便和同帧归档交叉核对。gRPC 服务仅绑定节点回环，由有认证的学校 SSH 隧道连接。服务从配置及处理器统计初始化，执行期间没有录像或标签读取入口。

**自主试次**将真实回包交给唯一的软件 Owner。**人工对照试次**另建一个独立的无电机 Owner，由正确的抓放许可、目标力和示范六轴驱动，保力夹爪仍由真实本地 GRU 计算。人工条件保留同样的学校远程推理，所有回包只作影子证据。在接管后的一次请求上，服务器明确等待 800 ms，以检验 Owner 的本地调度和 GRU 能否继续。严格保护一旦阻止自主试次继续，观察、网络与逐拍日志仍保持到录像结束。

计时范围从已解码录像输入起算。每个发包记录组装开始、实际 RPC 发送、上传确认回到工作站、回包返回、解码、实际消费开始及回调结束。确认耗时包含上行传输、gRPC 调度及确认返回。服务端记录本机解包、指定阻塞和完整模型计算的时长。所有相减的绝对时间都属于同一台计算机。服务端时长可以与工作站往返时长对照；往返减去服务端已测时长的余项还含调度及输出编码。冷模型加载、全服务首次推理、其余暖请求和注入阻塞分别统计。录像解码、相机采集、机械装置响应和物体运动不在本次链路实测内。

普通 200 ms 远程命令有效期、计划时域尚有动作槽、基于新鲜本地反馈的计划管理器接纳与实际软件 Owner 成功提交各自计数。相对计划一律用源观察解码。两次试验里 gRPC 的确认头都与最终回包一起交给应用层。用一个两端都能保证的区间统计真实阻塞期间的 GRU 提交。下界是“工作站收到回包 − 服务端推理时长 − 服务端阻塞时长”，上界是“工作站发送请求 + 服务端解包时长 + 服务端阻塞时长”。无论那次实际网络传输如何分配给上行与下行，这个区间都完全位于服务器等待期间。

## 复现

在学校的 `~/work/force-vla/runs/b601-system-stage4/network/` 放入当前项目 `examples/force_teacher/b601_joint_rpc.py` 与 `run_b601_joint_rpc.sbatch` 并通过 Slurm 启动。全卡使用 gpuB；分片备选使用 miggpuB 的 `gpu:3g.40gb:1`。两种分配共享同一服务锁，首次实测只采用其中一份。作业需要已经存在的阶段三模型、处理器与原冻结 Python 环境。同一目录下 `ready-作业号.json` 仅供已认证账户和本机客户端使用，其中含短期 RPC 凭据。

```powershell
uv run --no-sync python examples/force_teacher/run_b601_network_replay.py JOB --mode unified --condition normal --lead-seconds 8
uv run --no-sync python examples/force_teacher/run_b601_network_replay.py JOB --mode oracle --condition server_block --lead-seconds 8
uv run --no-sync python examples/force_teacher/run_b601_network_replay.py JOB --finish
uv run --no-sync python examples/force_teacher/score_b601_network_replay.py
```

在每种条件的录像子目录，`obs-*.npz` 和 `reply-*.json` 是原始收发字节，`requests.json` 保存逐包时钟和哈希，`ticks.csv` 保存工作站每一实际消费拍，`runtime` 保存 Owner 的每拍决定和实际软件提交。若最后一个回包迟于录像结束，保留原始内容并记为尾包，不补写消费。重复试验使用新 `--output`，以便保留第一份实测。
