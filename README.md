# Manim_Fourier

使用旋转向量与傅里叶级数重建文字和 SVG 路径的 Manim 动画项目。

## 推荐环境

当前 ManimCE 实现使用以下可复现环境：

- Python 3.12
- Manim Community 0.22.1
- uv 负责 Python、虚拟环境、依赖与锁文件管理

在仓库根目录执行：

```powershell
uv sync
uv run manim checkhealth
uv run pytest -q
uv run ruff check .
```

运行不依赖 LaTeX 的 SVG 示例：

```powershell
uv run manim -pql ManimCE/draw_fourier.py SVGDefault
```

仅执行场景、不输出媒体文件：

```powershell
uv run manim -ql --format=none ManimCE/draw_fourier.py SVGDefault
```

渲染结果位于 `media/`，项目虚拟环境位于 `.venv/`；二者均不会提交到 Git。使用 `Tex` 或 `MathTex` 的场景还需要系统安装 LaTeX，Windows 推荐 MiKTeX。

`uv.lock` 应提交到版本控制，以便其他机器通过 `uv sync` 复现相同依赖。

## ManimCairo

该文件夹下的程序是 [[OUTDATED\] ManimCairo tutorial - Fourier Scene - YouTube](https://www.youtube.com/watch?v=2tTshwWTEic)  视频下给出的程序，基于 [ManimCairo](https://github.com/3b1b/manim/tree/cairo-backend) 版本的

## ManimCE

该文件夹下的程序是适配到社区版的 [ManimCE](https://github.com/manimCommunity/manim) 实现的

## 链接到：

[当傅里叶拿起画笔——manim_fourier 程序分享、、、_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1q84y187EK/?vd_source=43a4b55496ceb031cd19527449c3aa23)

[兔年到，manim画个兔_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV18G4y1F7Uk/?spm_id_from=333.788.recommend_more_video.1&vd_source=43a4b55496ceb031cd19527449c3aa23)

[当傅里叶拿起画笔 | Jermain Liu](https://jermainliu.github.io/p/8719.html)

