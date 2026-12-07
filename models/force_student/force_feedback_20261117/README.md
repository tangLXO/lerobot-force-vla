# 本机固定部署权重

`force.pt` 是 `outputs/student_closed_loop_20261117/paired_finetune/force.pt` 的逐字节副本，没有重训或转换。SHA256：`1a3fcc2e3de085c84886f5a4137a2a026814e8dcbb5c737cbedc4cf61646249d`。

有实时力、causal_contact_observation_v1、20帧历史GRU，输出夹爪参考速度deg/s。模型只学习参考重置后的力反馈动作；Owner处理重置、历史、动作合成和保护。

默认上位机从根目录 `b601_student_default.json` 加载并校验本文件；不要用训练输出覆盖它。完整可用范围与未验证项见 `examples/force_teacher/DESKTOP_UI.md`。此权重和本机校准/COM端口配置须随部署文件一起保留，不能仅复制启动脚本到另一台机器。
