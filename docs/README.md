# RT-Counter 项目主页（本地版）

双击 `index.html` 就能在浏览器里打开。页面不依赖任何网络资源，字体、公式和图片都在本文件夹里，断网也能完整显示。

## 文件说明

| 路径 | 内容 |
| --- | --- |
| `index.html` | 页面本身，样式、脚本和数据都在这一个文件里 |
| `assets/fsc/` | 首屏和流程动画用的 FSC147 原图（鸟、葡萄、鸡翅） |
| `assets/rec/`、`assets/fail/` | REC-8K 示例和两个失败案例，取自论文定性图 |
| `assets/diag/` | 特征响应四个阶段的图 |
| `assets/method/` | 架构图和特征增强器图，由 `eswa/figs` 中的 `framework_v8.svg`、`feature_enhancer.svg` 渲染 |
| `assets/fonts/` | Instrument Serif、Geist、Geist Mono 字体（SIL Open Font License） |

## 发布到 GitHub Pages

把本文件夹里的全部内容复制到仓库的 `docs/` 目录，在仓库 Settings → Pages 中把来源设为 `main` 分支的 `/docs`，几分钟后即可通过 `https://<用户名>.github.io/<仓库名>/` 访问。

## 需要更新的数字

下列数字来自稿件中标红的 `\tbd`，3090 统一重测后需要替换：

- 112.5 FPS（缓存提示词）、91.0 FPS（含文本编码）
- 每帧 8.9 ms、11.0 ms；grounding 类方法 125–195 ms、5–8 FPS
- 范式对比图中 YOLOE 的 >100 FPS

在 `index.html` 里搜索这些数字直接修改即可。“结果”一节的时间预算条按 200 ms 满格换算，改毫秒数时要同步修改对应 `style` 里的 `width`（宽度百分比 = 毫秒数 ÷ 2）。FSC147 对比图的数据在文件末尾 `<script id="rtc-data">` 的 `fscTable` 字段中。

## 数据来源

首屏播放器里的真值点和预测点，是从 `pr/figs_src` 的定性图 SVG 中按图像差分提取的坐标，数量与图上标注一致（鸟 61、葡萄 42、鸡翅 23）。其余数字和表格均取自 `eswa/` 下的稿件。
