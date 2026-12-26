# -*- coding: utf-8 -*-
"""Build 16-slide RideSense defense presentation for 柒思妙想战队."""

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[2]
CHARTS = ROOT / "deliverables" / "charts"
OUT_PPT = ROOT / "deliverables" / "RideSense.pptx"

# Palette
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_DARK = RGBColor(30, 41, 59)        # #1E293B
C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_TEAL = RGBColor(13, 148, 136)      # #0D9488
C_ORANGE = RGBColor(234, 88, 12)     # #EA580C
C_GREEN = RGBColor(22, 163, 74)      # #16A34A
C_PURPLE = RGBColor(124, 58, 237)    # #7C3AED
C_RED = RGBColor(220, 38, 38)        # #DC2626
C_SLATE = RGBColor(100, 116, 139)    # #64748B
C_BG = RGBColor(248, 250, 252)       # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(226, 232, 240)   # #E2E8F0
C_SOFT_BLUE = RGBColor(239, 246, 255)
C_SOFT_TEAL = RGBColor(240, 253, 250)
C_SOFT_ORANGE = RGBColor(255, 247, 237)
C_SOFT_GREEN = RGBColor(240, 253, 244)

FONT_CN = "Microsoft YaHei"
REPO_URL = "https://gitee.com/my531654994/ridesense"


def new_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False, radius=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and radius is not None:
        sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    return sh


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=C_DARK,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_CN
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=12, color=C_DARK, space_after=5):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = f"▸ {lead}："
            r1.font.name = FONT_CN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_CN
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▸ {item}"
            r.font.name = FONT_CN
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_img_fit(slide, img_path, x, y, max_w, max_h):
    p = Path(img_path)
    if not p.exists():
        add_rect(slide, x, y, max_w, max_h, C_BORDER, C_SLATE)
        add_text(slide, x, y + max_h / 2 - 0.2, max_w, 0.4, f"[缺失图片: {p.name}]",
                 size=12, color=C_RED, align=PP_ALIGN.CENTER)
        return
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    cx = x + (max_w - w) / 2
    cy = y + (max_h - h) / 2
    slide.shapes.add_picture(str(p), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def add_header(slide, title, tag, page_num, total_pages=16):
    set_bg(slide, C_BG)
    add_rect(slide, 0, 0, 13.333, 0.08, C_BLUE)
    add_rect(slide, 0.55, 0.28, 1.90, 0.30, C_SOFT_BLUE, C_BLUE, 0.8, rounded=True)
    add_text(slide, 0.55, 0.30, 1.90, 0.26, tag, size=10.5, bold=True, color=C_BLUE,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 2.60, 0.22, 10.1, 0.44, title, size=20.5, bold=True, color=C_NAVY)
    add_rect(slide, 0.55, 0.74, 12.23, 0.02, C_BORDER)
    add_text(slide, 0.55, 7.12, 9.6, 0.28,
             "柒思妙想战队 · RideSense（驭见）电动自行车全场景安全智能监测系统",
             size=9.5, color=C_SLATE)
    add_text(slide, 11.6, 7.12, 1.18, 0.28, f"{page_num} / {total_pages}",
             size=9.5, bold=True, color=C_SLATE, align=PP_ALIGN.RIGHT)


def add_kpi_card(slide, x, y, w, h, value, label, sub="", accent=C_BLUE):
    add_rect(slide, x, y, w, h, C_WHITE, C_BORDER, 1.0, rounded=True)
    add_rect(slide, x, y, 0.08, h, accent)
    add_text(slide, x + 0.18, y + 0.10, w - 0.26, 0.46, value, size=21, bold=True, color=accent)
    add_text(slide, x + 0.18, y + 0.56, w - 0.26, 0.28, label, size=11.5, bold=True, color=C_NAVY)
    if sub:
        add_text(slide, x + 0.18, y + 0.84, w - 0.26, 0.32, sub, size=9.2, color=C_SLATE)


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=10.2):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE
    for r_idx, row in enumerate(rows):
        bg = C_WHITE if r_idx % 2 == 0 else C_BG
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_CN
            r.font.size = Pt(font_size - 0.5)
            r.font.bold = (c_idx == 0)
            r.font.color.rgb = C_DARK
    return tbl


def build():
    prs = new_prs()
    blank = prs.slide_layouts[6]

    # =========================================================================
    # P1: Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 13.333, 0.12, C_BLUE)
    add_rect(s1, 0.65, 0.72, 2.75, 0.38, C_BLUE, rounded=True)
    add_text(s1, 0.65, 0.75, 2.75, 0.32, "项目实战答辩 · 柒思妙想战队", size=12, bold=True, color=C_WHITE,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(s1, 0.65, 1.28, 6.2, 0.85, "RideSense（驭见）", size=39, bold=True, color=C_WHITE)
    add_text(s1, 0.65, 2.12, 6.0, 1.0, "基于 YOLO26 与二级复核机制的\n电动自行车全场景安全智能监测系统",
             size=19.5, bold=True, color=RGBColor(147, 197, 253))
    add_text(s1, 0.65, 3.28, 5.9, 1.35,
             "• 4 大生产场景：电梯入梯 · 夜间低照度 · 明火烟雾 · 骑行头盔\n"
             "• 工程低误报闭环：5 分片无泄漏负样本 + 二级复核 + 空间关联过滤\n"
             "• 实时双端口交付：全员权重 < 20 MB · HTTP :5000 + HTTPS :5443",
             size=12.5, color=RGBColor(203, 213, 225))

    add_rect(s1, 0.65, 4.78, 5.85, 1.92, C_DARK, RGBColor(59, 130, 246), 1.0, rounded=True)
    add_text(s1, 0.85, 4.90, 5.45, 1.72,
             "战队成员：马毓悦 · 刘晟言 · 荆创鑫 · 张栗豆 · 安国栋 · 蔡阳\n"
             f"代码仓库（Gitee）：{REPO_URL}\n"
             "一键启动：python server.py（自动启用双端口 HTTP + HTTPS）\n"
             "局域网摄像头：HTTPS 自动自签名证书 + 前端拍照检测兜底",
             size=11.0, color=RGBColor(226, 232, 240), valign=MSO_ANCHOR.MIDDLE)

    add_rect(s1, 6.85, 1.15, 5.95, 5.05, C_DARK, C_BLUE, 1.5, rounded=True)
    add_img_fit(s1, ROOT / "docs/assets/ridesense_hero.jpg", 6.95, 1.25, 5.75, 4.42)
    add_text(s1, 6.95, 5.72, 5.75, 0.40,
             "四场景真实训练权重端到端推理输出总览（P0 / P1 / P2 分级告警）",
             size=10.2, color=RGBColor(148, 163, 184), align=PP_ALIGN.CENTER)

    # =========================================================================
    # P2: Team Introduction & Division (柒思妙想)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "战队介绍：「柒思妙想」6 人分工与仓库协作", "战队介绍", 2)

    add_rect(s2, 0.55, 0.92, 12.23, 0.78, C_SOFT_BLUE, C_BLUE, 1.0, rounded=True)
    add_text(s2, 0.78, 1.00, 11.77, 0.62,
             "战队名称：柒思妙想（6 人全栈并行小组）  |  协作策略：零改 YOLO 底层源码 + 独立目录/分支开发 + 统一 Flask API 契约，合并零冲突\n"
             f"代码仓库（Gitee）：{REPO_URL}（MIT 开源 · 含全部 < 20 MB 生产权重、实测报告与复现脚本）",
             size=11.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)

    add_table(
        s2, 0.55, 1.90, 12.23, 4.18,
        ["成员", "模块 / 专属分支", "交付权重 (体积)", "核心职责与业务价值", "关键实测指标"],
        [
            ["马毓悦", "模块 1 · 电梯入梯\nfeat/m1-elevator", "scene_a_best.pt\n(19.38 MB)",
             "项目统筹 & 场景 A 数据清洗、A1 vs A2 100 轮对照与 4 工况压力测试",
             "mAP@0.5 92.38%\nebike P 98.4% · 0 误判"],
            ["刘晟言", "模块 2 · 骑行头盔\nfeat/m2-helmet", "scene_c_best.pt\n(19.38 MB)",
             "场景 C 三组分辨率消融（s@640/m@640/s@960）与 C4 全天候精调",
             "白天 88.32% · 夜增 85.17%\ntwo_wheeler AP 96.48%"],
            ["荆创鑫", "模块 3 · 明火烟雾\nfeat/m3-fire", "scene_b_best.pt\n(19.35 MB)",
             "5 分片 D-Fire MD5+灰度指纹严格去泄漏、负样本混训与色相保护",
             "框级 77.46% · 事件级\nfire 90.43% / smoke 90.85%"],
            ["张栗豆", "模块 4 · 二级复核\nfeat/m4-verify", "stage2_cls / pose\n(3.04 / 7.51 MB)",
             "verify_roi 火情复核、零样本双载判定与「有车才判头盔」空间过滤",
             "Top-1 94.38% · 35/35 单测\n联合压至 1/80 (1.2%) 误报"],
            ["安国栋", "模块 5 · 横评加速\nfeat/m5-bench", "bench_v26n_fp16.onnx\n(4.76 MB)",
             "RTX 3060 640px 五代 YOLO 公平横评、帕累托图与 ONNX FP16 测速",
             "26n 139.4 FPS (1.50×)\n26s P=94.07% 全场第一"],
            ["蔡阳", "模块 6 · 夜间部署\nfeat/m6-deploy", "scene_night_best.pt\n(19.37 MB)",
             "夜间域对齐增强、Adaptive Gamma+CLAHE、Flask/HTTPS 与前端控制台",
             "test_night 89.87% (+10.36%)\nHTTP :5000 + HTTPS :5443"],
        ],
        col_widths=[1.10, 2.05, 2.10, 4.38, 2.60],
        font_size=10.0,
    )

    add_rect(s2, 0.55, 6.24, 12.23, 0.68, C_WHITE, C_TEAL, 1.0, rounded=True)
    add_text(s2, 0.78, 6.32, 11.77, 0.52,
             "部署方式：启动 python server.py 自动打印本机与局域网 HTTP 控制台及 HTTPS 实时摄像头地址   |   健康检查 /api/health",
             size=11.5, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # P3: Project Background (Business × Tech)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "项目背景：业务痛点与「技术 × 业务」破局价值", "项目背景", 3)
    add_kpi_card(s3, 0.55, 0.95, 2.9, 1.18, "4 大场景", "全链路安全闭环", "入梯 / 夜间 / 消防 / 骑行", C_BLUE)
    add_kpi_card(s3, 3.65, 0.95, 2.9, 1.18, "零硬件改造", "利旧现有监控摄像头", "替代易损物理阻车器", C_TEAL)
    add_kpi_card(s3, 6.75, 0.95, 2.9, 1.18, "1/80 (1.2%)", "无泄漏纯负样本误报", "负样本 + 二级复核降 95.2%", C_ORANGE)
    add_kpi_card(s3, 9.85, 0.95, 2.9, 1.18, "< 20 MB", "全员权重轻量可部署", "单份显存 · 局域网双端口", C_PURPLE)

    add_table(
        s3, 0.55, 2.38, 12.23, 4.45,
        ["业务痛点场景", "传统治理方式", "核心业务 / 工程缺陷", "RideSense 技术 × 业务方案与告警级别"],
        [
            ["违规入梯 / 楼道违停\n(elevator / night)",
             "物理阻车栏\n人工巡楼",
             "阻车器易损坏且误拦婴儿车/轮椅；夜间暗光监控噪点大、漏检严重",
             "技术：bicycle 对照类 + 100 张婴儿车/轮椅难负样本 + 夜间 Adaptive Gamma/CLAHE\n业务：保护消防通道、减少物业投诉 → 输出 P1 高危告警"],
            ["车棚 / 楼道起火隐患\n(fire)",
             "烟感报警器\n人工抽查",
             "烟感响应严重滞后；晚霞、车尾红灯、蒸汽极易触发假火警消耗信任",
             "技术：5 分片无泄漏 D-Fire + 19.5% 负样本 + hsv_h=0.003 + verify_roi 复核\n业务：事件级 fire 召回 90.43%、误报 1/80 → 输出 P0 紧急告警"],
            ["骑行未戴头盔 / 双载\n(riding / verify)",
             "校门保安劝导\n高峰临检",
             "远景头盔像素极小易漏检；常规检测易把步行路人误判为未戴头盔",
             "技术：960px 全天候模型 + 0.85×车高「有车才判头盔」+ 零样本姿态计数双载\n业务：覆盖全天候出入时段、避免误抓路人 → 输出 P2 违规告警"],
        ],
        col_widths=[2.25, 1.65, 3.25, 5.08],
        font_size=10.5,
    )

    # =========================================================================
    # P4: Architecture & Live Entry (ip:port)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "系统架构与部署方案：技术 × 业务闭环", "系统架构", 4)
    add_img_fit(s4, CHARTS / "08_system_architecture_pipeline.png", 0.55, 0.88, 12.23, 4.78)
    add_rect(s4, 0.55, 5.76, 12.23, 1.20, C_WHITE, C_BLUE, 1.0, rounded=True)
    add_text(s4, 0.78, 5.86, 11.77, 1.00,
             "一键部署与多端访问（启动命令：python server.py，默认双端口）：\n"
             "• 双端口服务：HTTP 控制台（:5000）+ 自动自签名 HTTPS 实时摄像头（:5443，含本机与局域网 IP SAN），启动时终端自动打印访问地址\n"
             "• 摄像头兼容：首次打开 HTTPS 点「高级 → 继续前往」；前端内置一键「切换 HTTPS 开镜头」与 HTTP 可用「拍照检测」兜底\n"
             "• 架构亮点：单份显存统一托管 · auto/real/mock 运行模式解耦 · 私网段白名单与精确 CORS · .pt/.onnx 自动切换",
             size=10.8, color=C_DARK, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # P5: Optimization Strategy & Model Selection (1) - 安国栋
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "优化策略（一）：RTX 3060 五代 YOLO 横评与加速", "优化与选型", 5)
    add_img_fit(s5, CHARTS / "01_why_yolo26_benchmark.png", 0.50, 0.88, 12.33, 4.70)
    add_rect(s5, 0.55, 5.70, 12.23, 1.28, C_SOFT_BLUE, C_BLUE, 0.9, rounded=True)
    add_bullets(s5, 0.72, 5.78, 11.9, 1.15, [
        ("公平同口径基准", "RTX 3060 Laptop 6 GB · datasets/scene_a (1,280/160/160) · 640px · 30 epochs · seed=42 · ONNX FP16 CUDAExecutionProvider。"),
        ("YOLO26 定位与抗误报胜出（全面优于 YOLOv5s）", "YOLO26s 严苛定位 mAP@50-95=71.04%（较 YOLOv5s 68.89% 高 +2.15%）、Precision=94.07% 全场第一（+1.99%）、计算量更低（22.74 vs 24.04 GFLOPs）；26n 达 72.82% / 139.4 FPS。"),
        ("全员超 30 FPS 实时线", "4 个生产权重 FP16 ONNX 实测：elevator 106.5 / night 81.8 / fire 81.5 / riding(960px) 51.5 FPS（待机低频起步仍远超实时线）。"),
    ], size=10.8, space_after=3)

    # =========================================================================
    # P6: Optimization Strategy & Model Selection (2) - Pareto Dual Panel
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "优化策略（二）：帕累托前沿与 n/s 分级用模", "优化与选型", 6)
    add_img_fit(s6, ROOT / "members/m5_bench/report/ppt_model_selection.png", 0.50, 0.86, 12.33, 4.70)
    add_rect(s6, 0.55, 5.62, 12.23, 1.40, C_WHITE, C_TEAL, 1.0, rounded=True)
    add_bullets(s6, 0.72, 5.70, 11.9, 1.26, [
        ("为什么优于 YOLOv5s", "宽松 mAP@0.5 仅差 0.66%（均超 122 FPS，远超实时线），但 YOLO26s 严苛定位 mAP@50-95 高 +2.15%（71.04% vs 68.89%）、Precision 高 +1.99%（94.07% 第一）、Recall 高 +0.55%、计算量更低（22.74 vs 24.04 GFLOPs），且支持可选 NMS-Free 与 detect/cls/pose 同族统一。"),
        ("为什么主力检测选 YOLO26s 而非 26n", "GPU 仅差 0.98 ms（8.15 vs 7.17 ms），但 26s 在复杂消防场景将 mAP 从 49.4% 拉升至 77.5%、纯负误报从 29/80 压至 1/80。"),
        ("n / s 分级最经济", "4 大主力检测用 YOLO26s（<20 MB）；二级复核（26n-cls, 3.04 MB）、双载姿态（26n-pose, 7.51 MB）与边缘交付（4.76 MB）用 YOLO26n。"),
    ], size=10.3, space_after=3)

    # =========================================================================
    # P7: Datasets & Analysis
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "数据集及分析：公开数据清洗避坑与 6 组控制变量实验", "数据与分析", 7)
    add_table(
        s7, 0.55, 0.95, 12.23, 5.85,
        ["模块 / 负责人", "公开数据集与规模", "数据清洗避坑与泄漏防护", "严格控制变量对照实验"],
        [
            ["M1 电梯入梯\n马毓悦 (scene_a)",
             "electric-bicycle-entering-elevator\n1,600 张 (1,280 / 160 / 160)",
             "全取 573 张 bicycle 对照类；丢弃 person 框；保留 100 张婴儿车/轮椅空标难负样本",
             "A1_base (无Mosaic/亮度) vs A2_aug (Mosaic+MixUp+hsv_v=0.6)，100 ep + 4 工况压测"],
            ["M2 骑行头盔\n刘晟言 (scene_c)",
             "helmetdataset + DeBoniz 近景\n+ 夜间合成（C4 共 2,663 张）",
             "过滤工地安全帽；保留完整未删框 1,618 原标防远景漏检；另建 scene_c_v2 清晰头消融集",
             "C1(s@640) vs C3(m@640) vs C2(s@960) 三组消融 + C4_allweather_plus 全天候精调"],
            ["M3 明火烟雾\n荆创鑫 (scene_b)",
             "5 个 D-Fire Parquet 分片\n2,880 正 + 697 负 (19.5%)",
             "重映射 0:fire,1:smoke；MD5 + 16×16 灰度指纹剔除旧集泄漏的 23 张负样本，独立 80 张纯负",
             "B1_v3_s (无负, 45 ep) vs B2_v3_s (+19.5% 负 + hsv_h=0.003 保色相, 75 ep)"],
            ["M4 二级复核\n张栗豆 (stage2)",
             "D-Fire 自裁 ROI 800 张\n(train 640 / val 160)",
             "真值框外扩 25% 上下文；仅将存在且为空的标签视为负样本，杜绝路径错配误标",
             "M4_n (yolo26n-cls) vs M4_s (yolo26s-cls) + 零样本 Pose + 35 条单测"],
            ["M5 五代横评\n安国栋 (bench)",
             "datasets/scene_a 真实电梯集\n1,280 / 160 / 160 (203 目标)",
             "锁定 seed=42、统一 640px/30ep/batch=12/amp=True 与 CUDAExecutionProvider 测速",
             "v5su / v10s / v12s / v26n / v26s 同条件训练评测 + 4 生产权重 ONNX FP16 测速"],
            ["M6 夜间专版\n蔡阳 (night)",
             "scene_a + make_night.py\n1,920 张混训 / 160 张暗测",
             "模拟 Gamma(1.9~3.1)+色偏+眩光+噪点；519 张同步增强实现训推域对齐",
             "6 组消融：普通版 / 旧夜间版 / N2_night_v2 × (原图 vs 自适应对比度增强)"],
        ],
        col_widths=[1.85, 2.65, 3.85, 3.88],
        font_size=9.8,
    )

    # =========================================================================
    # P8: Scene A - 马毓悦
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "场景 A（电梯入梯违停）：A1 vs A2 压测结果", "项目成果", 8)
    add_img_fit(s8, CHARTS / "03_scene_a_stress_test.png", 0.50, 0.90, 12.33, 4.55)
    add_kpi_card(s8, 0.55, 5.62, 2.90, 1.25, "92.38%", "独立 test mAP@0.5", "超 88% 验收线 (+4.38%)", C_BLUE)
    add_kpi_card(s8, 3.65, 5.62, 2.90, 1.25, "0 误判", "bicycle → ebike", "59 辆普通自行车零误报", C_GREEN)
    add_kpi_card(s8, 6.75, 5.62, 2.90, 1.25, "+20.97%", "门开强逆光 mAP 优势", "A2 维持 92.03%，A1 暴跌至 71.06%", C_ORANGE)
    add_kpi_card(s8, 9.85, 5.62, 2.90, 1.25, "+21.87%", "暗光+遮挡 ebike R", "60ep 入平台，100ep P 达 98.4%", C_PURPLE)

    # =========================================================================
    # P9: Scene B - 荆创鑫
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "场景 B（明火烟雾消防）：无泄漏重训与抑误报", "项目成果", 9)
    add_img_fit(s9, CHARTS / "04_scene_b_fire_upgrade.png", 0.50, 0.88, 12.33, 4.68)
    add_rect(s9, 0.55, 5.68, 12.23, 1.28, C_SOFT_ORANGE, C_ORANGE, 0.9, rounded=True)
    add_bullets(s9, 0.72, 5.76, 11.9, 1.15, [
        ("严格去泄漏防作弊", "5 分片 D-Fire 按 MD5 + 16×16 灰度指纹剔除旧集隐性混入的 23 张泄漏负样本，重训 B1_v3_s vs 现役 B2_v3_s (75 ep, 19.35 MB)。"),
        ("事件级达标 + 误报骤降 95.2%", "框级 mAP@0.5=77.46% (+28.06% vs 一期)；事件级 @0.35 召回 fire 90.43% / smoke 90.85% 双达标；80 纯负 21/80 → 3/80 → +verify_roi 1/80 (1.2%)。"),
        ("真实演示验证", "Flask verify=true：fire.jpg 检出 3 个 P0 复核框，demo_fire_smoke.jpg 检出 6 个 P0 框，sunset.jpg 晚霞图保持 0 告警。"),
    ], size=10.6, space_after=3)

    # =========================================================================
    # P10: Scene C - 刘晟言
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "场景 C（骑行头盔小目标）：消融与全天候升级", "项目成果", 10)
    add_img_fit(s10, CHARTS / "05_scene_c_helmet_ablation.png", 0.50, 0.88, 12.33, 4.68)
    add_rect(s10, 0.55, 5.68, 12.23, 1.28, C_SOFT_TEAL, C_TEAL, 0.9, rounded=True)
    add_bullets(s10, 0.72, 5.76, 11.9, 1.15, [
        ("三组消融结论", "清晰头 scene_c_v2 证明：提高分辨率 s@960 (90.91%, 14.43 ms, 19.4 MB) 同时优于放大骨干 m@640 (90.22%, 17.20 ms, 42.0 MB, 爆显存) 与 s@640 (88.66%)。"),
        ("回归防线与 C4 全天候精调", "保留完整 1,618 原标 + 300 no_helmet 重采样 + 98 近景 + 647 夜间图：白天 88.32% (no_helmet AP 77.28%)，夜间增强 85.17% (+11.73% vs 旧暗图)。"),
        ("「有车才判头盔」业务闭环", "联动 two_wheeler (AP 96.48%) 向上外扩 0.85×车高过滤步行路人（ped_filter: 2→1；double_ebike: 检出 0.744；riding 夜间检出 10 目标）。"),
    ], size=10.5, space_after=3)

    # =========================================================================
    # P11: Scene Night - 蔡阳
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "场景 Night（夜间低照度）：训推对齐消融实证", "项目成果", 11)
    add_img_fit(s11, CHARTS / "06_scene_night_ablation.png", 0.50, 0.90, 12.33, 4.65)
    add_rect(s11, 0.55, 5.68, 12.23, 1.28, C_WHITE, C_PURPLE, 0.9, rounded=True)
    add_bullets(s11, 0.72, 5.76, 11.9, 1.15, [
        ("关键反直觉发现（域失配陷阱）", "对普通版 (A+) 或旧夜间版 (B+) 在推理端强行加对比度增强，mAP@0.5 反而暴跌 10.6%~19.4%！原因是训练域未见过增强分布。"),
        ("训推对齐破局", "N2_night_v2 训练集同步引入 519 张增强暗光图，推理端搭配 Adaptive Gamma + LAB CLAHE（1~2 ms），mAP@0.5 达 89.87%（+10.36% vs A）。"),
        ("能力复用至头盔场景", "提取 is_low_light() (L<85) 接入 scene=riding，实现夜间自动增强并切用夜间辅助车框检测器，前端同步展示增强图。"),
    ], size=10.6, space_after=3)

    # =========================================================================
    # P12: Night Visual A/B Comparison (Both Elevator & Riding!)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "夜间增强实景 A/B 可视化对比", "可视化成果", 12)

    add_rect(s12, 0.55, 0.92, 12.23, 2.95, C_WHITE, C_BLUE, 1.0, rounded=True)
    add_img_fit(s12, ROOT / "members/m6_deploy/report/cmp_night_vs_day_01.jpg", 0.65, 0.98, 12.03, 2.52)
    add_text(s12, 0.70, 3.53, 11.93, 0.28,
             "【夜间电瓶车 A/B 对比】左：普通版 scene_a_best 原始暗图（漏检 det=0）  ｜  右：scene_night_best + 自适应增强（检出 2 辆 ebike，置信 0.77 / 0.38）",
             size=10.2, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    add_rect(s12, 0.55, 4.02, 12.23, 2.95, C_WHITE, C_TEAL, 1.0, rounded=True)
    add_img_fit(s12, ROOT / "members/m2_helmet/report/cmp_riding_night.jpg", 0.65, 4.08, 12.03, 2.52)
    add_text(s12, 0.70, 6.63, 11.93, 0.28,
             "【夜间头盔 A/B 对比】左：C3_allweather_s960 原始暗图（det=8）  ｜  右：现役 C4_allweather_plus + 自动低照度增强（det=10，含远景骑行者）",
             size=10.2, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    # =========================================================================
    # P13: Stage-2 Verification & Double Riding - 张栗豆
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "二级复核、零样本双载与空间过滤", "核心机制", 13)
    add_img_fit(s13, CHARTS / "07_stage2_verify_cls.png", 0.50, 0.88, 8.20, 3.65)
    add_rect(s13, 8.85, 0.93, 3.93, 3.55, C_WHITE, C_BORDER, 1.0, rounded=True)
    add_text(s13, 9.02, 1.06, 3.6, 0.35, "三大插件与工程防线", size=13.2, bold=True, color=C_NAVY)
    add_bullets(s13, 9.02, 1.46, 3.6, 2.95, [
        ("fail-open 安全原则", "模型缺失或异常时返回 (True, 1.0)，宁保告警不静默漏火。"),
        ("延迟加载 + 35/35 单测", "按需加载省显存，含 6 条 RidingHelmetFilterTest 全通过。"),
        ("零样本双载", "yolo26n-pose 960px 髋/肩锚点 + 站立膝角≥150°过滤 + 全图回退。"),
        ("空间关联过滤", "filter_riding_no_helmet() 外扩 0.85×车高剔除步行路人。"),
    ], size=10.2, space_after=5)

    add_rect(s13, 0.55, 4.68, 5.95, 2.28, C_WHITE, C_BORDER, 0.8, rounded=True)
    add_img_fit(s13, ROOT / "members/m4_verify/report/screenshots/sunset_rejected.jpg", 0.65, 4.76, 3.0, 2.10)
    add_text(s13, 3.75, 4.82, 2.65, 1.96,
             "晚霞拦截 & 联合抑误报\n\nverify_roi(sunset.jpg)\n→ (False, 0.000)\n\n联合 B2_v3_s 80 纯负\n3/80 → 1/80 (1.2%)",
             size=10.6, bold=True, color=C_DARK)

    add_rect(s13, 6.83, 4.68, 5.95, 2.28, C_WHITE, C_BORDER, 0.8, rounded=True)
    add_img_fit(s13, ROOT / "members/m4_verify/report/screenshots/double_ride.jpg", 6.95, 4.76, 2.2, 2.10)
    add_text(s13, 9.25, 4.82, 3.40, 1.96,
             "零样本双载判定实测\n\ncount_riders(double_ebike)\n→ riders_count = 2\n自动追加 P2 double_riding\n\n车旁路人 3/4 精准过滤",
             size=10.6, bold=True, color=C_DARK)

    # =========================================================================
    # P14: All Models Acceptance Summary
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "项目成果全景：全组 7 份权重验收总表（全部达标）", "项目成果", 14)
    add_img_fit(s14, CHARTS / "02_all_models_overview.png", 0.50, 0.88, 12.33, 4.30)
    add_table(
        s14, 0.55, 5.26, 12.23, 1.76,
        ["场景 / 模块 (负责人)", "交付权重", "体积", "核心实测指标", "验收状态"],
        [
            ["电梯入梯 A2 (马毓悦)", "scene_a_best.pt", "19.38 MB", "mAP@0.5 92.38% · ebike P 98.4% · ONNX 106.5 FPS", "✅ 超额达标"],
            ["夜间专版 N2 (蔡阳)", "scene_night_best.pt", "19.37 MB", "test_night 89.87% (+10.36%) · ONNX 81.8 FPS", "✅ 显著达标"],
            ["骑行头盔 C4 (刘晟言)", "scene_c_best.pt", "19.38 MB", "白天 88.32% · 夜增 85.17% · ONNX 51.5 FPS", "✅ 全面达标"],
            ["明火烟雾 B2v3 (荆创鑫)", "scene_b_best.pt", "19.35 MB", "框级 77.46% · 事件级 90.4%/90.9% · 复核后 1/80", "✅ 全面达标"],
            ["复核&ONNX (张栗豆/安国栋)", "stage2_cls / v26n_fp16", "3.04 / 4.76 MB", "Top-1 94.38% · 35/35 单测 · 26n 139.4 FPS (1.50×)", "✅ 全部达标"],
        ],
        col_widths=[2.45, 2.25, 1.45, 4.48, 1.60],
        font_size=9.5,
    )

    # =========================================================================
    # P15: Optimization Summary, Honest Limits & Future Work (Full-Height Bento Grid)
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "核心优化策略总结、诚实能力边界与演进路线", "总结与展望", 15)

    # Left column: 5 numbered strategy cards with right-side KPI pills
    add_rect(s15, 0.55, 0.90, 6.25, 0.44, C_BLUE, rounded=True, radius=0.08)
    add_text(s15, 0.72, 0.94, 5.90, 0.36, "五大核心优化策略与工程沉淀（实测可复用）",
             size=13.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    strategies = [
        ("01", "增强决定恶劣工况上限",
         "常规 test A1/A2 仅差 0.16%；A2 强逆光稳守 92.03%、暗光 83.52%。",
         "+20.97%", "强逆光 mAP 优势", C_BLUE, C_SOFT_BLUE),
        ("02", "无泄漏负样本 + 二级复核治本",
         "MD5+16×16 灰度指纹剔 23 张泄漏图，B2_v3_s + verify_roi 压至 1/80。",
         "-95.2%", "纯负误报降幅", C_ORANGE, C_SOFT_ORANGE),
        ("03", "小目标提分辨率优于放大骨干",
         "scene_c_v2 消融证实 s@960 (90.91%, 14.4ms) 完胜 m@640 (42MB 爆显存)。",
         "90.91%", "s@960 消融精度", C_TEAL, C_SOFT_TEAL),
        ("04", "夜间增强必须训推域对齐",
         "普通版强加增强暴跌 -10.6%；混入 519 张增强图训练后全面反超。",
         "+11.73%", "头盔夜增提升", C_PURPLE, RGBColor(245, 243, 255)),
        ("05", "双端口 HTTPS 打通局域网落地",
         "过滤 TUN 虚拟网卡 + 自动自签名 :5443，手机/平板一键开镜头演示。",
         "< 20 MB", "全员轻量交付", C_GREEN, C_SOFT_GREEN),
    ]
    for idx, (num, title, desc, kpi, kpi_sub, accent, soft_bg) in enumerate(strategies):
        cy = 1.44 + idx * 1.11
        add_rect(s15, 0.55, cy, 6.25, 1.00, C_WHITE, C_BORDER, 0.9, rounded=True, radius=0.06)
        add_rect(s15, 0.55, cy + 0.08, 0.08, 0.84, accent)
        add_rect(s15, 0.74, cy + 0.30, 0.40, 0.40, accent, rounded=True, radius=0.18)
        add_text(s15, 0.74, cy + 0.30, 0.40, 0.40, num,
                 size=11.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 1.24, cy + 0.12, 3.82, 0.30, title,
                 size=10.8, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 1.24, cy + 0.42, 3.82, 0.48, desc,
                 size=9.2, color=C_DARK, valign=MSO_ANCHOR.TOP)
        add_rect(s15, 5.15, cy + 0.17, 1.52, 0.66, soft_bg, accent, 0.7, rounded=True, radius=0.10)
        add_text(s15, 5.15, cy + 0.21, 1.52, 0.35, kpi,
                 size=15.0, bold=True, color=accent, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 5.15, cy + 0.55, 1.52, 0.22, kpi_sub,
                 size=8.0, bold=True, color=C_SLATE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Right-top panel: 3 honest capability boundary cards
    add_rect(s15, 7.02, 0.90, 5.76, 0.44, C_ORANGE, rounded=True, radius=0.08)
    add_text(s15, 7.19, 0.94, 5.42, 0.36, "诚实能力边界（公开口径 · 不回避短板）",
             size=13.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    limits = [
        ("框级 vs 事件级口径",
         "D-Fire 火焰边界模糊使框级饱和于 77.5%，事件级召回已达 90.4%/90.9%；no_helmet 图召回 @0.25 为 84.88%。"),
        ("硬件评测口径",
         "4 生产权重 ONNX 测速于笔记本待机低频 210 MHz 起步；M4 分类耗时为 CPU 20.48 ms，V100 满血复测待补。"),
        ("单帧 2D 物理极限",
         "极端夜间红尾灯反光、浓白蒸汽团、紧贴车身重叠路人在单帧下仍存物理歧义（车旁路人过滤 3/4）。"),
    ]
    for idx, (l_title, l_desc) in enumerate(limits):
        ly = 1.44 + idx * 0.83
        add_rect(s15, 7.02, ly, 5.76, 0.75, C_SOFT_ORANGE, RGBColor(253, 186, 116), 0.8, rounded=True, radius=0.07)
        add_rect(s15, 7.02, ly + 0.08, 0.07, 0.59, C_ORANGE)
        add_text(s15, 7.19, ly + 0.07, 5.46, 0.24, l_title,
                 size=10.3, bold=True, color=RGBColor(154, 52, 18), valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 7.19, ly + 0.31, 5.46, 0.38, l_desc,
                 size=8.9, color=C_DARK, valign=MSO_ANCHOR.TOP)

    # Right-bottom panel: 3 phase roadmap cards
    add_rect(s15, 7.02, 4.06, 5.76, 0.44, C_TEAL, rounded=True, radius=0.08)
    add_text(s15, 7.19, 4.10, 5.42, 0.36, "未来二期演进路线（技术 × 业务闭环）",
             size=13.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    roadmap = [
        ("V2.1", C_TEAL, "时序抗误报升级",
         "引入多帧时序投票（火焰闪烁/烟柱上升）+ ByteTrack 跟踪，消除单帧物理歧义。"),
        ("V2.2", C_BLUE, "场景与样本扩展",
         "扩展飞线充电 / 独立锂电池进梯检测；持续扩充近景未戴头盔样本。"),
        ("V2.3", C_NAVY, "生产部署 & 业务 KPI",
         "Nginx 正式 TLS + TensorRT + 多路 RTSP 并发；对接物业跟踪有效告警率与 MTTD。"),
    ]
    for idx, (ver, vc, r_title, r_desc) in enumerate(roadmap):
        ry = 4.60 + idx * 0.78
        add_rect(s15, 7.02, ry, 5.76, 0.70, C_WHITE, C_BORDER, 0.9, rounded=True, radius=0.07)
        add_rect(s15, 7.12, ry + 0.15, 0.72, 0.40, vc, rounded=True, radius=0.18)
        add_text(s15, 7.12, ry + 0.15, 0.72, 0.40, ver,
                 size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 7.96, ry + 0.08, 4.70, 0.24, r_title,
                 size=10.2, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_text(s15, 7.96, ry + 0.32, 4.70, 0.34, r_desc,
                 size=8.8, color=C_DARK, valign=MSO_ANCHOR.TOP)

    # =========================================================================
    # P16: Closing / Live Demo Entry
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, C_NAVY)
    add_rect(s16, 0, 0, 13.333, 0.12, C_TEAL)
    add_text(s16, 0.8, 1.75, 11.73, 0.50, "柒思妙想战队  ·  马毓悦 · 刘晟言 · 荆创鑫 · 张栗豆 · 安国栋 · 蔡阳",
             size=15, bold=True, color=RGBColor(147, 197, 253), align=PP_ALIGN.CENTER)
    add_text(s16, 0.8, 2.48, 11.73, 0.88, "感谢各位老师聆听！", size=42, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_rect(s16, 1.85, 3.85, 9.63, 2.10, C_DARK, C_TEAL, 1.2, rounded=True)
    add_text(s16, 2.05, 4.01, 9.23, 1.78,
             f"Gitee 仓库地址：{REPO_URL}\n"
             "一键启动：pip install -r requirements.txt  &&  python server.py\n"
             "启动后终端自动打印本机与局域网 HTTP 控制台（:5000）及 HTTPS 摄像头（:5443）地址\n"
             "首次打开局域网 HTTPS 点「高级 → 继续前往」即可授权实时摄像头",
             size=12.6, color=RGBColor(226, 232, 240), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    OUT_PPT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPT))
    print("PPT saved successfully:", OUT_PPT, "| slides:", len(prs.slides))


if __name__ == "__main__":
    build()
