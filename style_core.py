# -*- coding: utf-8 -*-
"""
style_core.py —— 云端版图片风格迁移核心逻辑

这个文件负责三件事：
1. 定义网页里可选的画风；
2. 优先使用随仓库内置的预训练模型，缺失时才按需下载；
3. 把上传的照片转换成对应风格。

六种艺术画风使用 OpenCV dnn 加载 fast-neural-style 的 .t7 预训练模型；
「卡通 · 美系色块」使用 OpenCV 的保边平滑、颜色聚类和轮廓提取算法；
「卡通 · AI 插画」使用 White-box CartoonGAN 的 ONNX 预训练模型，由
ONNX Runtime 推理（该模型带动态尺寸，OpenCV dnn 不能直接读取）。

运行环境：Python 3.10~3.12 / OpenCV 4.x / NumPy / ONNX Runtime。
7 个模型文件直接放在仓库的 models/ 目录里，云端部署后无需等待下载；
万一模型缺失，程序才会下载到运行环境的临时目录里，不会写回仓库。
"""

from __future__ import annotations

import os
import ssl
import tempfile
import time
import urllib.request
from typing import Any

import cv2
import numpy as np

# ============================================================
# 一、风格配置表
# ============================================================
# kind 表示处理方式：
#   torch       = OpenCV dnn 读取 .t7 艺术风格模型
#   filter      = 纯 OpenCV 算法，不需要模型
#   onnx_toon   = ONNX Runtime 读取 CartoonGAN 模型
# ============================================================

# 模型随仓库内置，下面这些地址只是「模型意外缺失时」的兜底下载源。
# GitHub Raw 指向本项目公开仓库，Streamlit 云端访问最快；
# Stanford 是 fast-neural-style 官方源，国内访问可能较慢。
_GITHUB_RAW = (
    "https://raw.githubusercontent.com/rui-zhang-ZHR/rui-style-transfer/main/models"
)
_STANFORD = "https://cs.stanford.edu/people/jcjohns/fast-neural-style/models"
_STANFORD_HTTP = "http://cs.stanford.edu/people/jcjohns/fast-neural-style/models"
_CARTOON_ONNX = (
    "https://huggingface.co/spaces/sayakpaul/cartoonizer-demo-onnx"
    "/resolve/main/cartoonizer.onnx"
)
_CARTOON_ONNX_MIRROR = (
    "https://hf-mirror.com/spaces/sayakpaul/cartoonizer-demo-onnx"
    "/resolve/main/cartoonizer.onnx"
)

STYLES: dict[str, dict[str, Any]] = {
    "starry_night": {
        "label": "梵高 · 星空",
        "desc": "旋转的星云与粗犷笔触，梵高《星月夜》的画风",
        "kind": "torch",
        "file": "starry_night.t7",
        "urls": [
            f"{_GITHUB_RAW}/starry_night.t7",
            f"{_STANFORD}/eccv16/starry_night.t7",
            f"{_STANFORD_HTTP}/eccv16/starry_night.t7",
        ],
    },
    "la_muse": {
        "label": "印象派 · 柔和笔触",
        "desc": "柔和的油画笔触，接近莫奈的印象派质感",
        "kind": "torch",
        "file": "la_muse.t7",
        "urls": [
            f"{_GITHUB_RAW}/la_muse.t7",
            f"{_STANFORD}/instance_norm/la_muse.t7",
            f"{_STANFORD_HTTP}/instance_norm/la_muse.t7",
        ],
    },
    "udnie": {
        "label": "抽象 · 柔彩",
        "desc": "《Udnie》风格，柔和平滑的抽象色块",
        "kind": "torch",
        "file": "udnie.t7",
        "urls": [
            f"{_GITHUB_RAW}/udnie.t7",
            f"{_STANFORD}/instance_norm/udnie.t7",
            f"{_STANFORD_HTTP}/instance_norm/udnie.t7",
        ],
    },
    "candy": {
        "label": "糖果 · 浓彩",
        "desc": "高饱和糖果色抽象纹理，适合风景和静物",
        "kind": "torch",
        "file": "candy.t7",
        "urls": [
            f"{_GITHUB_RAW}/candy.t7",
            f"{_STANFORD}/instance_norm/candy.t7",
            f"{_STANFORD_HTTP}/instance_norm/candy.t7",
        ],
    },
    "mosaic": {
        "label": "马赛克 · 碎片画",
        "desc": "玻璃马赛克拼贴效果，轮廓感强",
        "kind": "torch",
        "file": "mosaic.t7",
        "urls": [
            f"{_GITHUB_RAW}/mosaic.t7",
            f"{_STANFORD}/instance_norm/mosaic.t7",
            f"{_STANFORD_HTTP}/instance_norm/mosaic.t7",
        ],
    },
    "the_scream": {
        "label": "蒙克 · 呐喊",
        "desc": "《呐喊》风格，扭曲的天空与不安的笔触",
        "kind": "torch",
        "file": "the_scream.t7",
        "urls": [
            f"{_GITHUB_RAW}/the_scream.t7",
            f"{_STANFORD}/instance_norm/the_scream.t7",
            f"{_STANFORD_HTTP}/instance_norm/the_scream.t7",
        ],
    },
    "flat_cartoon": {
        "label": "卡通 · 美系色块",
        "desc": "大块平涂颜色、干净黑色描边，接近美漫插画；无需下载模型",
        "kind": "filter",
        "file": None,
        "urls": [],
    },
    "ai_cartoon": {
        "label": "卡通 · AI 插画",
        "desc": "White-box CartoonGAN 生成的细腻卡通插画，更偏动画质感",
        "kind": "onnx_toon",
        "file": "cartoonizer.onnx",
        "urls": [
            f"{_GITHUB_RAW}/cartoonizer.onnx",
            _CARTOON_ONNX,
            _CARTOON_ONNX_MIRROR,
        ],
    },
}

# 仓库里内置的 7 个模型。云端部署时随代码一起克隆，启动即可用。
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLED_MODEL_DIR = os.path.join(APP_DIR, "models")

# 仅当内置模型缺失时，才把兜底下载的文件放到系统临时目录，
# 避免向 Streamlit 的项目目录写入文件。
MODEL_DIR = os.environ.get(
    "STYLE_MODEL_DIR",
    os.path.join(tempfile.gettempdir(), "style_transfer_models"),
)

# fast-neural-style 训练时使用的 BGR 通道均值，推理前后要做同样处理
MEAN_BGR = (103.939, 116.779, 123.680)

# 模型文件最小合理体积；小于它就是错误页面或下载不完整
MIN_VALID_SIZE = 1024 * 1024


# ============================================================
# 二、模型下载与加载
# ============================================================

def model_path(style_key: str) -> str | None:
    """
    返回模型文件的完整路径；优先使用仓库内置文件。
    纯算法风格不需要模型，返回 None；内置文件缺失时返回临时目录路径，
    由 ensure_model() 负责兜底下载。
    """
    filename = STYLES[style_key]["file"]
    if not filename:
        return None

    bundled = os.path.join(BUNDLED_MODEL_DIR, filename)
    if os.path.exists(bundled) and os.path.getsize(bundled) >= MIN_VALID_SIZE:
        return bundled
    return os.path.join(MODEL_DIR, filename)


def is_model_ready(style_key: str) -> bool:
    """检查模型是否已下载且体积合理。纯算法风格永远就绪。"""
    path = model_path(style_key)
    if path is None:
        return True
    return os.path.exists(path) and os.path.getsize(path) >= MIN_VALID_SIZE


def _download_file(url: str, dest_path: str, timeout: int = 60) -> bool:
    """
    分块下载一个文件。成功返回 True，任何网络错误返回 False。
    使用浏览器 User-Agent，避免部分站点拒绝默认 Python 请求。
    timeout 是「整个文件」的总时限，避免慢速连接把网页请求一直挂住。
    """
    deadline = time.monotonic() + timeout
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StyleTransfer/1.0)"},
        )
        # Windows 本地偶尔会遇到证书吊销检查离线；云端 Linux 不受影响。
        # 这里只在默认 SSL 上下文失败时再尝试不校验证书的上下文。
        context = None
        try:
            response = urllib.request.urlopen(req, timeout=20, context=context)
        except Exception:
            context = ssl._create_unverified_context()
            response = urllib.request.urlopen(req, timeout=20, context=context)

        with response, open(dest_path, "wb") as f:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"下载超过 {timeout} 秒，主动放弃")
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        return True
    except Exception as exc:  # noqa: BLE001 - 网络错误需要展示给用户
        print(f"[下载失败] {url} -> {type(exc).__name__}: {exc}")
        return False


def ensure_model(style_key: str, force: bool = False) -> str | None:
    """
    确保当前风格所需模型已存在。优先返回仓库内置模型；
    只有内置文件缺失时，才按配置顺序尝试多个兜底下载地址。
    返回模型路径；纯算法风格返回 None；全部失败时抛出可读错误。
    """
    filename = STYLES[style_key]["file"]
    if not filename:
        return None

    bundled = os.path.join(BUNDLED_MODEL_DIR, filename)
    if os.path.exists(bundled) and os.path.getsize(bundled) >= MIN_VALID_SIZE:
        return bundled

    if not force and is_model_ready(style_key):
        return model_path(style_key)

    os.makedirs(MODEL_DIR, exist_ok=True)
    dest_path = os.path.join(MODEL_DIR, filename)
    info = STYLES[style_key]
    errors: list[str] = []

    for url in info["urls"]:
        ok = _download_file(url, dest_path)
        if ok and os.path.exists(dest_path) and os.path.getsize(dest_path) >= MIN_VALID_SIZE:
            return dest_path
        errors.append(url)
        if os.path.exists(dest_path):
            os.remove(dest_path)

    raise RuntimeError(
        f"「{info['label']}」模型缺失且下载失败。已尝试 "
        f"{len(errors)} 个地址，请稍后重试或换一种风格。"
    )


def load_engine(style_key: str) -> Any:
    """
    加载当前风格所需的推理引擎。网页会用缓存把这个对象常驻内存，
    这样同一种风格连续转换时不必重复加载模型。
    """
    info = STYLES[style_key]
    path = ensure_model(style_key)
    kind = info["kind"]

    if kind == "filter":
        return None
    if kind == "torch":
        return cv2.dnn.readNetFromTorch(path)
    if kind == "onnx_toon":
        import onnxruntime as ort

        session = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )
        return {
            "session": session,
            "input_name": session.get_inputs()[0].name,
        }
    raise ValueError(f"未知的风格类型：{kind}")


# ============================================================
# 三、单张图片的推理流程
# ============================================================

def _resize_to_limit(image_bgr: np.ndarray, max_side: int = 640) -> np.ndarray:
    """把最长边压到 max_side 以内，控制云端 CPU 的推理耗时和内存。"""
    h, w = image_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        image_bgr = cv2.resize(
            image_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return image_bgr


def _torch_stylize(image_bgr: np.ndarray, net: Any) -> np.ndarray:
    """用 .t7 fast-neural-style 模型做艺术风格迁移。"""
    h, w = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        image_bgr, 1.0, (w, h), MEAN_BGR, swapRB=False, crop=False
    )
    net.setInput(blob)
    output = net.forward().squeeze().transpose(1, 2, 0)
    output += MEAN_BGR
    output = np.clip(output, 0, 255).astype(np.uint8)
    return cv2.medianBlur(output, 3)


def _flat_cartoon(image_bgr: np.ndarray) -> np.ndarray:
    """
    美系平滑色块卡通：
    1. 保边平滑，压掉照片中的细碎纹理；
    2. K-Means 把颜色归纳成少量大色块；
    3. Canny 从平滑图里提取主要轮廓；
    4. 把黑色描边叠到色块图上。

    这是经典 OpenCV 卡通化算法，不需要神经网络模型，速度稳定。
    """
    # 保边平滑：颜色变平，但人物/物体的大边界仍保留
    smooth = cv2.edgePreservingFilter(
        image_bgr, flags=1, sigma_s=60, sigma_r=0.35
    )
    smooth = cv2.bilateralFilter(smooth, 9, 50, 50)

    # K-Means 颜色聚类：把上百万种颜色归纳成 9 个主要色块
    data = smooth.reshape((-1, 3)).astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        1.0,
    )
    _, labels, centers = cv2.kmeans(
        data, 9, None, criteria, 6, cv2.KMEANS_PP_CENTERS
    )
    flat = centers[labels.flatten()].reshape(smooth.shape).astype(np.uint8)

    # 轮廓：先模糊再从平滑图提 Canny，避免把背景噪点全画成黑线
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 45, 110)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edge_mask = cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(flat, edge_mask)


def _onnx_cartoon(image_bgr: np.ndarray, engine: Any) -> np.ndarray:
    """用 White-box CartoonGAN 的 ONNX 模型生成动画质感插画。"""
    # 这个生成网络要求宽高是 8 的倍数；先做轻微缩放，不裁掉画面。
    h, w = image_bgr.shape[:2]
    new_h, new_w = (h // 8) * 8, (w // 8) * 8
    if new_h != h or new_w != w:
        image_bgr = cv2.resize(
            image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA
        )

    # 训练时输入是 BGR、范围 [-1, 1]；输出同样是 BGR、范围 [-1, 1]
    blob = np.expand_dims(image_bgr.astype(np.float32) / 127.5 - 1.0, axis=0)
    result = engine["session"].run(
        None, {engine["input_name"]: blob}
    )[0]
    output = (np.squeeze(result) + 1.0) * 127.5
    output = np.clip(output, 0, 255).astype(np.uint8)
    return cv2.medianBlur(output, 3)


def stylize(
    image_bgr: np.ndarray,
    style_key: str,
    engine: Any,
    max_side: int = 640,
) -> np.ndarray:
    """
    把一张 OpenCV BGR 图片转换成指定风格，返回 BGR 结果图。

    参数：
        image_bgr : 上传图片解码后的 numpy 数组
        style_key : STYLES 里的风格 key
        engine    : load_engine() 返回的缓存推理引擎
        max_side  : 最长边限制，默认 640，兼顾清晰度与云端 CPU 速度
    """
    image_bgr = _resize_to_limit(image_bgr, max_side=max_side)
    kind = STYLES[style_key]["kind"]

    if kind == "torch":
        return _torch_stylize(image_bgr, engine)
    if kind == "filter":
        return _flat_cartoon(image_bgr)
    if kind == "onnx_toon":
        return _onnx_cartoon(image_bgr, engine)
    raise ValueError(f"未知的风格类型：{kind}")


def stylize_bytes(image_bytes: bytes, style_key: str, max_side: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """
    便捷封装：直接处理上传文件的字节流，返回 (原图BGR, 结果BGR)。
    主要用于命令行自测；网页为了复用模型缓存不走这个函数。
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("无法解析这张图片，请换一张 jpg/png/webp 试试")
    engine = load_engine(style_key)
    result = stylize(image_bgr, style_key, engine, max_side=max_side)
    return image_bgr, result


def attribution_text() -> str:
    """模型许可与来源说明：公开演示时必须在页面里保留。"""
    return (
        "艺术风格模型来自 Justin Johnson 等人的 fast-neural-style；"
        "「卡通 · AI 插画」使用 Xinrui Wang & Jinze Yu 的 "
        "White-box Cartoonization（CVPR 2020），依据 CC BY-NC-SA 4.0 "
        "许可仅用于非商业演示。OpenCV 4.5+ 使用 Apache 2.0 许可。"
    )
