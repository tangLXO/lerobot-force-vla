"""Generate and independently check the measured RPC table, including any registered second card."""
import csv
import json
from pathlib import Path
import numpy as np
import coverage as coverage_calc

HERE=Path(__file__).resolve().parent
CASES=("V100","H100")

def main():
    table=[]
    verified={}
    for tag in CASES:
        file=HERE/f"results-{tag}.json"
        if not file.is_file():
            continue
        report=json.loads(file.read_text(encoding="utf8"))
        assert tag in report["gpu"].upper()
        with (HERE/f"requests-{tag}.csv").open(encoding="utf-8-sig",newline="") as src:
            rows=list(csv.DictReader(src))
        assert [int(r["seq"]) for r in rows] == list(range(1,37))
        assert len({(r["steps"],r["repeat"],r["uid"],r["frame"]) for r in rows})==36
        for r in rows:
            t=[int(r[k]) for k in ("source_ns","send_ack_ns","returned_ns","enqueue_ns","consumer_ns")]
            assert t==sorted(t)
            age=(t[-1]-t[0])/1e6
            assert abs(age-float(r["consumer_age_ms"]))<1e-8
            assert (age<=200 and (t[-1]-t[0])//20_000_000<50)==(r["admitted"]=="True")
            assert int(r["input_bytes"])>1_840_000
        for n in (0,2,10):
            sub=[r for r in rows if int(r["steps"])==n]
            assert len(sub)==12
            def q(k,p): return np.percentile([float(r[k]) for r in sub],p)
            count=sum(r["admitted"]=="True" for r in sub)
            assert report["steps"][str(n)]["admitted"]==count
            vals=[report['gpu'], "整包回传" if n==0 else f"{n} 步", f"{q('server_ms',50):.2f}",
                  f"{q('roundtrip_ms',50):.1f}",f"{q('consumer_age_ms',50):.1f}",f"{q('consumer_age_ms',95):.1f}",f"{count}/12"]
            table.append("| "+" | ".join(vals)+" |")
        verified[tag]=dict(rows=len(rows),job=report["job"],device=report["gpu"],queue_comparison=report["steps"]["queue_max_abs_deg"])
    out=["# 学校服务器到工作站的异步推理实测","",
         "用同一当前力版 π0、同一组双摄录像观察、同一模型输入精度和固定噪声。结果从工作站形成请求开始计时，到本地 50 Hz 软件消费者第一次处理返回动作。原观察有效期为 200 ms。全部推理仅用于模拟消费者。","",
         "| 实测卡 | 请求 | 服务端中位 ms | 往返中位 ms | 消费年龄中位 ms | 消费年龄 P95 ms | 200 ms 内 |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: |",*table,"",
         "## 通信、计算与动作时效","",
         "工作站通过已认证的学校 SSH 通道接入计算节点的回环 gRPC 服务，复用 LeRobot 的 SendObservations / GetActions RPC、观察分块和消息类型。每次上传通过原加载器解出的两张 640×480 RGB 图像、七轴实测、双指力和原句。四份实际观察在本地预先打包，每份约 1.845 MB；服务端解包后用原预处理器。回包为 50×7 个物理角度和 50 个模式概率。测试负载采用无压缩 NumPy / JSON；日常桥的 Python pickle 编解码、摄像机采集和视频解码未计入。没有向电机发送指令。","",
         "接收线程独立于本地 50 Hz 消费循环。测试以一次一条在途请求控制负载，GetActions 异步先发起，然后上传观察。客户端以同一单调时钟记录请求产生、上传确认、动作返回、入队和消费；服务端单独记录解包到取回预测的时长，两台机器的绝对时钟不做相减。通过是指下一个真实软件消费拍的源观察年龄不超过 200 ms，且原计划仍有对应时隙。多客户端并发、重叠计划融合和断连恢复另需验证。","",
         "每张卡四个输入（瓶子 350、450 帧；玩偶 400、550 帧），每个条件含三遍交错的 12 次请求。图像从服务器存档拷回工作站后，测速时由工作站重新完整上传；模型必须从本次收到的图像和状态生成动作。十步输出用保存的已出队角度做复核。两步仅作延迟敏感性试验，未沿全程评价动作质量。空算回传走相同输入与 RPC，返回相同形状的零值，回包字节数略小。P95 为这 12 次有限样本的描述值。","",
         "形式上可以异步发送与收取，但只有原时效内被消费的动作和模式才能用于当前 Owner。V100 十步与两步均未到达这条线；本次 V100 上传和无模型回传单独测试则均可按时返回。","",
         "## 作业与复现","",
         "V100 作业 1890785 在 fat01 完成，4 个计划块与原归档逐轴最大角差均为 0°。首次作业 1890779 停在数据类型断言，发现原加载器返回原生 uint8 图像，修正打包后重新运行。计时采用修正后的完整作业。[V100 逐请求时间戳](requests-V100.csv) · [直接输出与统计](results-V100.json)",""]
    if (HERE/"mode_only/RESULTS.md").is_file():
        out += ["**单独返回现有模式头。** 另一次同节点 V100 作业提前结束于模式头，最短 604.8 ms；只保留读出需要的状态 token，最短 580.2 ms。每种路径暖后 12 次，均在服务端就超过 200 ms。四帧的 50 槽判定与完整十步一致。该作业没有同场记录完整十步用时，两次作业的数据只能各自判断是否按时返回。[纯模式实测与原始概率](mode_only/RESULTS.md)", ""]
    coverage_calc.main()
    cover=json.loads((HERE/"counterfactual.json").read_text())
    out+=["## 200 ms 的来源与可比较的另一种执行方式","",
          "200 ms 来源于这批示范的 Owner 配置，源时间戳由桥保留并在本地送出前再次检查。它约束现行接口。本轮没有用物理试验确定机器人能够容忍多旧的六轴计划或模式。[配置与送出检查](C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/force_control/runtime.py:1275) · [桥传递原观察时刻](C:/Users/BEAR/Desktop/lerobot-force-vla/src/lerobot/force_control/policy_bridge.py:103)","",
          "一个可检验的替代方案是保留每份计划的观察时刻，丢弃已经过去的时隙，只消费原计划剩余的六轴步。用各条件实测的12个往返时长依次重放，一次仅有一个请求在途，上一响应回来即采新观察并发送下一请求。独立改变本地20 ms消费时钟相位，去掉冷启动和流末端；此项只计算理想时间覆盖，不驱动 Owner、不给计划续期，也没有判断过期姿态对应的动作是否仍合适。",""]
    for tag,info in cover.items():
        for k in ("2","10"):
            obj=info[k]; c=obj["horizon_only"]
            out.append(f"- {tag}，{k}步。若仅按50步时域判断，每次回包还有 {obj['if_only_horizon_remaining_slots_min']}–{obj['if_only_horizon_remaining_slots_max']} 个原始时隙；连续运行的理想覆盖为 {c['percent_covered_min']:.2f}%–{c['percent_covered_max']:.2f}%。若等下一 50 Hz 拍才采新观察并发起请求，则为 {obj['grid_dispatch_horizon_only']['covered']}/{obj['grid_dispatch_horizon_only']['ticks']} 拍。")
    out+=["","覆盖率达到100%也只表明有时间编号合适的六轴动作。要选择这条路线，仍要在突然停手、换物或接触转换时比较旧计划和新观察，证明动作质量、可中断性和本地保护足以满足任务；模式授权与释放有独立的事件时效。证据支持先离线/模拟检验这套分工，同时保留更快模型或硬件配现行 TTL 的路线。[反事实调度与原始统计](counterfactual.json) · [复算程序](coverage.py)",""]
    mismatch=HERE/"device-1890780.json"
    if "H100" in verified:
        out.append("gpuB 作业 1890780 在 h002 正常完成，实际卡型为 NVIDIA H100 80GB HBM3。与 V100 的同四份输入逐字节相同，十步输出 1,400 个角度最大差 0.000244°，200 个模式阈值判定相同。H100 两步 12/12 在服务器 200 ms 内算完，6/12 在 200 ms 内返回工作站，1/12 在本地下一消费拍仍按时，年龄 187.861 ms。两张卡的 SSH 路由、时段和节点不同。若要接受两步部署，需另验任务动作质量与更广场景的长尾。[跨卡数据核对](cross_gpu.json) · [H100 逐请求](requests-H100.csv) · [H100 统计](results-H100.json)")
    elif mismatch.exists():
        actual=json.loads(mismatch.read_text())["actual"]
        out.append(f"gpuB 作业 1890780 实际分配的卡为 {actual}，硬件身份检查已中止 H100 实验。当前没有该作业的 H100 测量。[卡型回执](device-1890780.json)")
    else:
        out.append("gpuB 作业 1890780 等待调度。数小虾资源表列每节点 8 卡、每卡 80 GB；调度资源名是通用 gpu。在实际卡型确认前，H100 没有实测数字。[跟踪记录](status-1890780.txt)")
    out+=["","同一组服务器和客户端脚本用于两种卡，启动时校验实际设备、训练参数签名和配套处理器。集群脚本申请一张卡；服务只监听本机回环，完成测量即退出。复现用校方 Slurm 提交 bench.sbatch 并传入 V100 或 H100，在桌面仓库环境运行 client.py JOB TAG，再运行本脚本生成下表对应的回执。[作业脚本](bench.sbatch) · [服务端](serve.py) · [工作站消费者](client.py) · [复核脚本](summarize.py)",""]
    (HERE/"RESULTS.md").write_text("\n".join(out),encoding="utf8")
    (HERE/"verification.json").write_text(json.dumps(verified,indent=2)+"\n")
    print(verified)


if __name__=="__main__":
    main()

