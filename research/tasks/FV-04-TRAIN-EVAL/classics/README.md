
## 经典对照首轮

固定网格用 `7c456ba88d22253638bc7281162e567609967b4a`，自适应与成对仿真用 `eb3a61f28f2aff3c72fc2c8b305a726af8a5d755`。两个 64 × 60 网格分别选到 1.25、36。[固定整定](winner.json)与桌面历史逐次表哈希相同。[自适应整定](classics.json)另用训练侧四条标定。两种策略在 [216 个成对开发场景](classical.csv) 均完整、无保护且建力成功，计划窗 MAE 分别为 0.162819 和 0.162775 N。自适应计 4,003 次有效估计，16,669/54,000 拍调倍率，37,331 拍回到基础增益。全为假设接触，无真机操作。

从本工作树设置 PYTHONPATH 指向本树 src、根和 examples/force_student，单线程 CPU。完整网格与逐拍轨迹留在本机 outputs/fv04。

```powershell
uv run --no-sync python examples/force_student/stage9a_benchmark.py --tune-ip --output outputs/fv04/fixed
uv run --no-sync python -u -c "import fv04_bench as b; r=b.ROOT/'outputs/fv04'; b.tune_adaptive(r); b.compare_classics(r)"
```
