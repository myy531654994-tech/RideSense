# webui.py — 启动: 先运行 python server.py，再运行 python webui.py (访问 http://localhost:7860)
import base64
import os
import cv2
import gradio as gr
import numpy as np
import requests

FLASK_BASE = os.environ.get("RIDESENSE_API", "http://127.0.0.1:5000").rstrip("/")


def run_image(img_rgb, scene, conf, verify):
    if img_rgb is None:
        return None, {"code": 400, "message": "请先上传图片"}
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None, {"code": 400, "message": "图片编码失败"}

    try:
        resp = requests.post(
            f"{FLASK_BASE}/api/detect",
            data={"scene": scene, "conf": str(conf), "verify": str(verify).lower(), "return_image": "true"},
            files={"file": ("upload.jpg", buf.tobytes(), "image/jpeg")},
            timeout=60,
        ).json()
    except Exception as exc:
        return None, {"code": 500, "message": f"无法连接 Flask 服务 ({FLASK_BASE}): {exc}"}

    out_img = None
    if resp.get("annotated_image_base64"):
        b64 = resp["annotated_image_base64"].split(",", 1)[-1]
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        out_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        out_img = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        resp = {k: v for k, v in resp.items() if k != "annotated_image_base64"}  # 避免 UI 刷屏长 base64
    return out_img, resp


def run_video(video_path, scene, conf, verify):
    if not video_path:
        return None, "请先上传视频"
    try:
        with open(video_path, "rb") as f:
            resp = requests.post(
                f"{FLASK_BASE}/api/detect/video",
                data={"scene": scene, "conf": str(conf), "verify": str(verify).lower()},
                files={"file": ("video.mp4", f, "video/mp4")},
                timeout=300,
            ).json()
    except Exception as exc:
        return None, f"调用 Flask 视频接口失败: {exc}"

    if resp.get("code") != 200:
        return None, str(resp)
    stat = (
        f"场景: {resp['scene']} | 模型: {resp['model_file']} | "
        f"总帧数: {resp['total_frames']} | 平均推理 FPS: {resp['avg_fps']} | 告警命中: {resp['alerts_count']} 条"
    )
    return resp.get("output_video_path"), stat


with gr.Blocks(title="驭见（RideSense）电动自行车全场景安全智能监测系统") as demo:
    gr.Markdown("## 驭见（RideSense）电动自行车全场景安全智能监测系统（Gradio 前端 → Flask RESTful JSON 后端）")

    with gr.Tab("1. 图片检测"):
        with gr.Row():
            in_img = gr.Image(type="numpy", label="上传待测图片")
            out_img = gr.Image(type="numpy", label="检测结果")
        with gr.Row():
            dd_scene = gr.Dropdown(["elevator", "night", "fire", "riding"], value="elevator", label="场景切换")
            sl_conf = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="置信度阈值")
            chk_verify = gr.Checkbox(value=False, label="开启二级复核（火情抑误报 / 双载判定 / 骑行头盔过滤）")
            btn_img = gr.Button("调用 Flask 检测", variant="primary")
        out_json = gr.JSON(label="Flask 标准 JSON 响应报文")
        btn_img.click(run_image, [in_img, dd_scene, sl_conf, chk_verify], [out_img, out_json])

    with gr.Tab("2. 1080P 视频检测"):
        with gr.Row():
            in_vid = gr.Video(label="上传测试视频 (MP4)")
            out_vid = gr.Video(label="带标注输出视频")
        with gr.Row():
            v_scene = gr.Dropdown(["elevator", "night", "fire", "riding"], value="elevator", label="场景切换")
            v_conf = gr.Slider(0.10, 0.90, value=0.35, step=0.05, label="置信度阈值")
            v_verify = gr.Checkbox(value=False, label="开启二级复核（火情抑误报 / 双载判定 / 骑行头盔过滤）")
            btn_vid = gr.Button("调用 Flask 分析视频", variant="primary")
        out_stat = gr.Textbox(label="吞吐统计")
        btn_vid.click(run_video, [in_vid, v_scene, v_conf, v_verify], [out_vid, out_stat])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
