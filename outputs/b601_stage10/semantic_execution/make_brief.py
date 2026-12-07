"""Render the operator-facing one-page pilot brief from the checked physical artifacts."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
for name, face in (("YaHei", "msyh.ttc"), ("YaHeiBold","msyhbd.ttc")):
    pdfmetrics.registerFont(TTFont(name, str(Path("C:/Windows/Fonts")/face),subfontIndex=0))
W,H=A4
c=canvas.Canvas(str(ROOT/"RESULTS.pdf"),pagesize=A4,pageCompression=1)
c.setTitle("Force-VLA 语义执行与承托瓶先导")
c.setAuthor("B601 Force-VLA")
def label(x,y,s,size=10,bold=False,color="#1B2B32"):
    c.setFont("YaHeiBold" if bold else "YaHei",size)
    c.setFillColor(colors.HexColor(color))
    c.drawString(x,H-y,s)
def rule(y):
    c.setStrokeColor(colors.HexColor("#CDD8DB"))
    c.line(34,H-y,W-34,H-y)
label(34,35,"B601  /  FORCE-VLA                              实物先导与软件回放       2026-12-04",9,color="#476269")
label(34,73,"先修共同预载与命令提交时序",23,True)
label(34,98,"新增 4 抓（1 抓探测、3 次独立重抓） · 7 次通电 · 0 次评价接管 · 训练 0 步",11,True,"#17615E")
rule(112)
label(34,136,"三处语义执行问题",13,True)
for i,line in enumerate([
    "阶段换力　388 帧已给 B3 持力输入，原头仍选 3 N。显式分句约束后修订为 5 N，",
    "　　　　　17 拍软件反馈均消费 5 N；8 句双阶段开发题由 6/16 到 14/16。",
    "放稳意图　原视觉许可放手 0/4。人工提供独立承托证据后，明确松手 4/4 有内存开夹，",
    "　　　　　继续拿 0/4 误开。真实自动放稳和按语言松手仍待验证。",
    "条件续期　399 帧超过 200 ms 有效期 19.49 ms。新观测刷新可持到 406 帧；401 帧",
    "　　　　　注入取消后清条件、零提交。旧包重发不能续期。"
]): label(34,155+15*i,line,9.6)
rule(244)
label(34,266,"同一抓点的保持／开／闭真机响应",13,True)
plot=ROOT/"field/probe04_readback/probe04.png"
c.drawImage(str(plot),32,H-552,width=W-64,height=277,preserveAspectRatio=True,anchor="c",mask="auto")
label(34,565,"匹配组 1；20/100/200 ms 各 3/3 合格。编码器在这三个时距均未变码。",9.6)
label(34,581,"开向 280 ms、闭向 380 ms 首次变码。恢复前分别达 −0.131°、+0.022°，保持为 0°。",9.6)
rule(595)
label(34,618,"第一组独立重抓",13,True)
label(34,638,"控制格",9,True,"#32565A");label(128,638,"实际停止点",9,True,"#32565A");label(432,638,"预载 MAE / 时长",9,True,"#32565A")
rows=json.loads((ROOT/"field/block01/readback.json").read_bytes())
for i,(name,detail,r) in enumerate(zip(["冻结 BC","固定 I-P","自适应 I-P"],["第 17 拍提交超时，位置写完未知","八次短暂经过目标附近，均未稳定 160 ms","第 16 拍位置写完后超时，整拍 50.50 ms"],rows,strict=True)):
    y=659+21*i
    label(34,y,name,10,True);label(128,y,detail,9.6)
    label(432,y,f"{r['preload_native_mean_time_weighted_mae_N']:.3f} N / {r['preload_duration_s']:.2f} s",9.4)
label(34,725,"三格均停在共同预载，9 个目标窗未到达。两次时限保护，一次预载等候终止。",9.6)
label(34,741,"台面承托，操作者未见滑移或人工干预。三法的跟踪精度、悬空持物与排名仍未知。",9.6)
rule(756)
label(34,778,"下一步",10,True,"#17615E")
label(86,778,"定位迟写并复现预载振荡；再验证同起点接管。暂停后两组及新的 RL 对照。",9.2)
label(34,802,"历史实录　旧瓶 10→1 N 的三对整窗 SAC−I-P MAE 差为 −0.01476、+0.00840、+0.01465 N。",8.5,color="#49636A")
label(34,819,"完整报告、原始日志、逐帧表、评分与指纹均在同目录 RESULTS.md。",8.5,color="#49636A")
c.showPage();c.save()
