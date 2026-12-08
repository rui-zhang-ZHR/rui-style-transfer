# -*- coding: utf-8 -*-
"""
streamlit_app.py —— 图片风格迁移工具（公开云端版）

部署在 Streamlit Community Cloud 后，任何人都可以通过浏览器打开，
上传照片、选择风格、查看原图与结果并下载 PNG。

本地自测：
    streamlit run streamlit_app.py
云端入口文件也用这个名字，方便在部署页面直接选择。
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import streamlit as st

from style_core import (
    STYLES,
    attribution_text,
    ensure_model,
    is_model_ready,
    load_engine,
    stylize,
)

# ------------------------------------------------------------
# 页面基础设置
# ------------------------------------------------------------
st.set_page_config(
    page_title="照片一键变名画 · 图片风格迁移",
    page_icon="🎨",
    layout="centered",
)

st.title("🎨 照片一键变名画")
st.caption(
    "上传一张照片，选择艺术画风或卡通风格，几秒钟生成新图片。"
    "基于 OpenCV 与预训练模型，无需训练。"
)

# ------------------------------------------------------------
# 模型/引擎缓存
# ------------------------------------------------------------
# 7 个模型已随仓库内置，正常情况下 load_engine 会直接读取本地文件；
# 只有内置模型意外缺失时才会触发兜底下载。缓存后不会重复加载模型。
# ------------------------------------------------------------
@st.cache_resource(show_spinner="正在准备风格模型...")
def get_engine(style_key: str):
    return load_engine(style_key)


# ------------------------------------------------------------
# 左边栏：风格选择
# ------------------------------------------------------------
with st.sidebar:
    st.header("🖌️ 选择风格")

    labels = {info["label"]: key for key, info in STYLES.items()}
    label = st.selectbox(
        "画风",
        list(labels.keys()),
        help="切换风格后点「开始转换」重新生成",
    )
    style_key = labels[label]
    info = STYLES[style_key]
    st.caption(info["desc"])

    # 卡通风格允许调节效果强度；艺术画风保持模型原始效果
    if info["kind"] in ("filter", "onnx_toon"):
        strength = st.slider(
            "卡通效果强度",
            min_value=50,
            max_value=100,
            value=85,
            step=5,
            help="数值越低越接近原图，适合人像；100% 是完整卡通效果",
        )
    else:
        strength = 100

    st.divider()
    st.subheader("📦 模型状态")
    if info["file"] is None:
        st.success("当前风格为纯 OpenCV 算法，无需模型 🎉")
    elif is_model_ready(style_key):
        st.success("当前风格模型已内置并就绪 🎉")
    else:
        st.info("内置模型缺失，第一次转换时会尝试下载")

    if st.button("🔄 重新检查当前模型"):
        with st.spinner("正在检查并下载模型..."):
            ensure_model(style_key)
        st.cache_resource.clear()
        st.success("模型已重新准备")

    st.divider()
    st.caption("公开演示版：图片仅用于即时转换，不长期保存。")
    st.caption("请勿上传含敏感信息的照片。")


# ------------------------------------------------------------
# 主区域：上传图片 + 转换
# ------------------------------------------------------------
MAX_UPLOAD_MB = 8
uploaded = st.file_uploader(
    "📤 上传你的照片",
    type=["jpg", "jpeg", "png", "webp"],
    help=f"支持 jpg / png / webp，最大 {MAX_UPLOAD_MB}MB",
)

convert_clicked = st.button(
    "🪄 开始转换",
    type="primary",
    disabled=(uploaded is None),
)

if convert_clicked and uploaded is not None:
    # 简单限流：同一浏览器会话两次转换至少间隔 2 秒，避免误触连点
    now = time.time()
    last = st.session_state.get("last_convert", 0.0)
    if now - last < 2.0:
        st.warning("转换太频繁了，请等 2 秒再试一次 🙂")
    else:
        image_bytes = uploaded.getvalue()
        if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"图片超过 {MAX_UPLOAD_MB}MB，请先压缩后再上传")
        else:
            try:
                with st.spinner(f"正在用「{label}」画你的照片，请稍候..."):
                    arr = np.frombuffer(image_bytes, dtype=np.uint8)
                    original_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if original_bgr is None:
                        raise ValueError("无法解析这张图片，请换一张 jpg/png/webp 试试")

                    # 确保模型存在，然后取缓存引擎并推理
                    ensure_model(style_key)
                    engine = get_engine(style_key)
                    result_bgr = stylize(
                        original_bgr, style_key, engine, max_side=640
                    )

                    # 卡通强度：把结果和原图按比例混合，降低强度时更自然
                    if strength < 100:
                        alpha = strength / 100.0
                        original_for_blend = cv2.resize(
                            original_bgr,
                            (result_bgr.shape[1], result_bgr.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                        result_bgr = cv2.addWeighted(
                            result_bgr, alpha,
                            original_for_blend, 1.0 - alpha,
                            0,
                        )

                st.session_state["original"] = original_bgr
                st.session_state["result"] = result_bgr
                st.session_state["used_style"] = label
                st.session_state["last_convert"] = now
            except Exception as exc:  # noqa: BLE001 - 云端错误信息需要可读
                st.error(f"转换出错：{exc}")
                st.info(
                    "常见原因：内置模型文件缺失且兜底下载地址暂时不可用，"
                    "或图片文件损坏。可以换一种风格，或稍后点左边栏"
                    "「重新检查当前模型」。"
                )


# ------------------------------------------------------------
# 结果展示与下载
# ------------------------------------------------------------
if "result" in st.session_state:
    st.divider()
    st.subheader(f"🖼️ 效果对比（风格：{st.session_state['used_style']}）")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**原图**")
        st.image(
            cv2.cvtColor(st.session_state["original"], cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )
    with col2:
        st.markdown("**转换结果**")
        st.image(
            cv2.cvtColor(st.session_state["result"], cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

    ok, buf = cv2.imencode(".png", st.session_state["result"])
    if ok:
        st.download_button(
            "⬇️ 下载结果 (PNG)",
            data=buf.tobytes(),
            file_name="stylized_result.png",
            mime="image/png",
        )

    st.caption(
        "💡 转换速度取决于云端 CPU 与图片大小；"
        "人像觉得效果太重，可把「卡通效果强度」调到 60~75%。"
    )

# ------------------------------------------------------------
# 许可与来源说明
# ------------------------------------------------------------
with st.expander("ℹ️ 模型来源与许可说明"):
    st.write(attribution_text())
    st.markdown(
        "- [fast-neural-style 项目](https://github.com/jcjohnson/fast-neural-style)\n"
        "- [White-box Cartoonization 官方项目](https://github.com/SystemErrorWang/White-box-Cartoonization)\n"
        "- [CC BY-NC-SA 4.0 许可](https://creativecommons.org/licenses/by-nc-sa/4.0/)\n"
        "- [OpenCV 许可](https://opencv.org/license/)"
    )
    st.caption("本工具仅用于学习与课程演示，禁止商业使用。")
