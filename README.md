# 照片一键变名画 · 图片风格迁移工具（云端版）

一个基于 Python + OpenCV + Streamlit 的图片风格迁移网页工具。上传照片后可选择六种艺术画风或两种卡通风格，在线生成并下载结果图片。

## 功能

- 六种艺术画风：梵高星空、印象派、抽象柔彩、糖果浓彩、马赛克、蒙克呐喊
- **卡通 · 美系色块**：大块平涂颜色 + 干净黑色描边，纯 OpenCV 算法，无需模型
- **卡通 · AI 插画**：White-box CartoonGAN 预训练模型，偏动画插画质感
- 卡通效果强度可调节
- 原图 / 结果并排对比，结果可下载为 PNG
- 7 个模型随仓库内置，云端启动无需等待下载；缺失时才有兜底下载

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

浏览器打开 `http://localhost:8501`。

## 部署到 Streamlit Community Cloud

1. 把本目录所有文件上传到公开 GitHub 仓库 `rui-zhang-ZHR/rui-style-transfer`，包括 `models/` 里的 7 个模型。
2. 打开 <https://share.streamlit.io>，用同一个 GitHub 账号登录。
3. 点击 **Create app / New app**，选择该仓库、分支 `main`、入口文件 `streamlit_app.py`。
4. 应用名称填 `rui-style-transfer`，高级设置中选择 Python 3.12。
5. 点击 **Deploy**，等待几分钟后获得 `rui-style-transfer.streamlit.app` 网址（若名称被占用，平台会要求换一个相近名称）。

免费版在连续 12 小时无人访问后会休眠，下一位访客打开时会唤醒。

## 文件说明

| 文件 | 作用 |
|---|---|
| `streamlit_app.py` | Streamlit 网页界面与上传/下载交互 |
| `style_core.py` | 风格配置、内置模型读取、兜底下载、推理核心、卡通算法 |
| `models/` | 7 个预训练模型文件（约 106MB），随仓库一起部署 |
| `requirements.txt` | Python 依赖 |
| `.streamlit/config.toml` | 上传大小、headless 等服务端设置 |
| `NOTICE.md` | 模型来源、许可与非商业声明 |

## 隐私说明

上传图片只用于当前这一次转换，程序不把图片写入磁盘或长期保存；但转换过程发生在云端服务器，请勿上传含敏感信息的照片。

## 许可

本工具仅用于学习、课程作业与非商业公开演示。详见 `NOTICE.md`。
