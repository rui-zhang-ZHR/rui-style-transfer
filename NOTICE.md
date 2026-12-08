# 模型来源与许可声明

本工具仅用于学习、课程汇报和非商业公开演示。

## 1. 六种艺术风格模型

使用 Justin Johnson、Alexandre Alahi、Li Fei-Fei 的 **fast-neural-style** 预训练模型。模型文件来自作者公开的 Stanford 项目页面。

- 项目：<https://github.com/jcjohnson/fast-neural-style>
- 论文：*Perceptual Losses for Real-Time Style Transfer and Super-Resolution*, ECCV 2016
- 用途：通过 OpenCV `cv2.dnn.readNetFromTorch` 加载 `.t7` 模型做前向推理
- 本仓库的 `models/` 目录内置了这 6 个 `.t7` 文件，仅用于学习与非商业演示

## 2. CartoonGAN「AI 插画」模型

使用 Xinrui Wang 与 Jinze Yu 的 **White-box Cartoonization** 预训练模型的 ONNX 版本。

- 官方项目：<https://github.com/SystemErrorWang/White-box-Cartoonization>
- 论文：*Learning to Cartoonize Using White-box Cartoon Representations*, CVPR 2020
- ONNX 模型来源：<https://huggingface.co/spaces/sayakpaul/cartoonizer-demo-onnx>
- 本仓库的 `models/cartoonizer.onnx` 即该 ONNX 模型文件，随项目一同分发
- 官方项目许可：**CC BY-NC-SA 4.0**
- 许可全文：<https://creativecommons.org/licenses/by-nc-sa/4.0/>
- 重要限制：**禁止商业使用**；公开部署需保留本声明、原作者署名及许可链接

## 3. OpenCV

- OpenCV 4.5 及以上版本采用 Apache License 2.0
- 许可说明：<https://opencv.org/license/>

## 4. 本工具代码

本工具代码仅作为课程/学习演示的非商业示例提供，不包含任何训练过程。若未来需要商业使用，应先替换或取得 CartoonGAN 模型的商业授权。
