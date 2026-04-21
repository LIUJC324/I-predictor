from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "docs" / "model_system_architecture.png"
CANVAS_SIZE = (2360, 1280)

BG = "#f6f8fc"
TEXT = "#0f172a"
MUTED = "#475569"
BORDER = "#cbd5e1"
CARD_BORDER = "#64748b"
ARROW = "#64748b"


def pick_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = []
    if bold:
        font_candidates.extend(
            [
                Path("C:/Windows/Fonts/msyhbd.ttc"),
                Path("C:/Windows/Fonts/simhei.ttf"),
                Path("C:/Windows/Fonts/msyh.ttc"),
            ]
        )
    else:
        font_candidates.extend(
            [
                Path("C:/Windows/Fonts/msyh.ttc"),
                Path("C:/Windows/Fonts/simsun.ttc"),
                Path("C:/Windows/Fonts/arial.ttf"),
            ]
        )
    for path in font_candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def rounded_box(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    fill,
    outline,
    radius: int,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)


def draw_shadow_card(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    fill,
    outline,
    radius: int = 18,
    shadow_offset: tuple[int, int] = (0, 8),
    shadow_fill=(15, 23, 42, 22),
    width: int = 2,
) -> None:
    x1, y1, x2, y2 = rect
    sx, sy = shadow_offset
    rounded_box(draw, (x1 + sx, y1 + sy, x2 + sx, y2 + sy), shadow_fill, shadow_fill, radius=radius, width=1)
    rounded_box(draw, rect, fill, outline, radius=radius, width=width)


def line_height(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return bbox[3] - bbox[1]


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            candidate = current + ch
            if current and draw.textlength(candidate, font=font) > max_width:
                lines.append(current.rstrip())
                current = ch.lstrip()
            else:
                current = candidate
        if current:
            lines.append(current.rstrip())
    return lines or [""]


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    fill=TEXT,
    spacing: int = 4,
) -> int:
    lines = wrap_text(draw, text, font, max_width)
    draw.multiline_text((x, y), "\n".join(lines), font=font, fill=fill, spacing=spacing)
    return y + len(lines) * line_height(draw, font) + max(0, len(lines) - 1) * spacing


def block_height(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    spacing: int,
) -> int:
    lines = wrap_text(draw, text, font, max_width)
    return len(lines) * line_height(draw, font) + max(0, len(lines) - 1) * spacing


def fit_card_fonts(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    title: str,
    body: str,
    base_title_size: int = 17,
    base_body_size: int = 14,
    min_title_size: int = 13,
    min_body_size: int = 11,
    padding: int = 18,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    x1, y1, x2, y2 = rect
    max_width = x2 - x1 - padding * 2
    available_height = y2 - y1 - padding * 2 - 8

    for title_size in range(base_title_size, min_title_size - 1, -1):
        for body_size in range(base_body_size, min_body_size - 1, -1):
            title_font = pick_font(title_size, bold=True)
            body_font = pick_font(body_size, bold=False)
            total_height = block_height(draw, title, title_font, max_width, 5)
            if body:
                total_height += 8 + block_height(draw, body, body_font, max_width, 5)
            if total_height <= available_height:
                return title_font, body_font

    return pick_font(min_title_size, bold=True), pick_font(min_body_size, bold=False)


def draw_title_chip(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill,
    text_fill="#ffffff",
) -> None:
    rounded_box(draw, rect, fill, fill, radius=18, width=1)
    x1, y1, x2, y2 = rect
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (y2 - y1 - th) / 2 - 2), text, font=font, fill=text_fill)


def draw_group(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    chip_text: str,
    chip_fill,
    subtitle: str,
    section_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    small_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill,
    outline,
) -> None:
    draw_shadow_card(draw, rect, fill=fill, outline=outline, radius=22, shadow_offset=(0, 10), width=2)
    x1, y1, _, _ = rect
    draw_title_chip(draw, (x1 + 20, y1 + 18, x1 + 190, y1 + 56), chip_text, section_font, chip_fill)
    draw_wrapped_text(draw, x1 + 22, y1 + 70, subtitle, small_font, max_width=220, fill=MUTED)


def draw_card(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    title: str,
    body: str,
    accent,
    label_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    small_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    draw_shadow_card(draw, rect, fill="#ffffff", outline=CARD_BORDER, radius=16, shadow_offset=(0, 6), width=2)
    x1, y1, x2, _ = rect
    rounded_box(draw, (x1, y1, x2, y1 + 8), accent, accent, radius=16, width=1)
    fit_title_font, fit_body_font = fit_card_fonts(draw, rect, title, body)
    current_y = draw_wrapped_text(
        draw,
        x1 + 18,
        y1 + 18,
        title,
        fit_title_font,
        max_width=x2 - x1 - 36,
        fill=TEXT,
        spacing=5,
    )
    draw_wrapped_text(
        draw,
        x1 + 18,
        current_y + 8,
        body,
        fit_body_font,
        max_width=x2 - x1 - 36,
        fill=MUTED,
        spacing=5,
    )


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    label: str,
    label_center_x: int,
    label_y: int,
    small_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    draw.line((start, end), fill=ARROW, width=4)
    x2, y2 = end
    arrow = [(x2, y2), (x2 - 14, y2 - 8), (x2 - 14, y2 + 8)]
    draw.polygon(arrow, fill=ARROW)
    bbox = draw.textbbox((0, 0), label, font=small_font)
    tw = bbox[2] - bbox[0]
    pill = (label_center_x - tw // 2 - 12, label_y - 6, label_center_x + tw // 2 + 12, label_y + 24)
    rounded_box(draw, pill, (255, 255, 255, 240), (226, 232, 240, 255), radius=13, width=1)
    draw.text((label_center_x - tw / 2, label_y - 1), label, font=small_font, fill=MUTED)


def main() -> None:
    image = Image.new("RGBA", CANVAS_SIZE, BG)
    draw = ImageDraw.Draw(image, "RGBA")

    title_font = pick_font(34, bold=True)
    section_font = pick_font(18, bold=True)
    label_font = pick_font(17, bold=True)
    small_font = pick_font(14, bold=False)
    meta_font = pick_font(15, bold=False)

    draw_wrapped_text(draw, 48, 34, "i-predictor 模型系统架构图", title_font, max_width=900, fill=TEXT)
    draw_wrapped_text(
        draw,
        50,
        82,
        "主流程：输入接入 -> 数据标准化 -> 跟踪与样本构建 -> 模型训练 -> 输出产物",
        meta_font,
        max_width=980,
        fill=MUTED,
    )

    upstream_rect = (40, 140, 340, 520)
    standard_rect = (390, 140, 840, 665)
    tracking_rect = (890, 140, 1280, 650)
    training_rect = (1330, 140, 1800, 805)
    output_rect = (1850, 140, 2320, 720)
    bottom_rect = (40, 840, 2320, 1190)

    draw_group(
        draw,
        upstream_rect,
        "1. 上游输入",
        "#2563eb",
        "接入原始视频、检测结果和数据集标注。",
        section_font,
        small_font,
        fill="#eef5ff",
        outline="#a5c8ff",
    )
    draw_group(
        draw,
        standard_rect,
        "2. 数据标准化",
        "#16a34a",
        "将不同来源的数据统一整理为标准帧级结构。",
        section_font,
        small_font,
        fill="#eefcf3",
        outline="#9ae6b4",
    )
    draw_group(
        draw,
        tracking_rect,
        "3. 样本构建",
        "#d97706",
        "完成目标关联、历史组织和监督样本切片。",
        section_font,
        small_font,
        fill="#fff8e8",
        outline="#f6c76b",
    )
    draw_group(
        draw,
        training_rect,
        "4. 模型训练",
        "#9333ea",
        "基于样本数据完成训练、评估和 checkpoint 保存。",
        section_font,
        small_font,
        fill="#faf2ff",
        outline="#d8b4fe",
    )
    draw_group(
        draw,
        output_rect,
        "5. 输出产物",
        "#475569",
        "形成模型权重、指标记录和可视化展示结果。",
        section_font,
        small_font,
        fill="#f8fafc",
        outline="#cbd5e1",
    )

    upstream_cards = [
        ((62, 230, 318, 300), "原始视频", "用于视频级推理演示与效果渲染。"),
        ((62, 325, 318, 395), "KITTI 跟踪标注", "用于样本构建、验证与可视化预览。"),
        ((62, 420, 318, 490), "YOLO JSON / JSONL", "作为通用检测结果输入，便于后续统一处理。"),
    ]
    for rect, title, body in upstream_cards:
        draw_card(draw, rect, title, body, "#60a5fa", label_font, small_font)

    standard_cards = [
        (
            (418, 230, 812, 330),
            "KITTI 标注转换",
            "convert_kitti_tracking_labels_to_yolo_jsonl.py\nKITTI 标注 -> YOLO 风格逐检测行",
            "#4ade80",
        ),
        (
            (418, 350, 812, 450),
            "YOLO 结果标准化",
            "convert_yolo_results_to_motion_jsonl.py\nYOLO 输出 -> FrameDetections JSONL",
            "#4ade80",
        ),
        (
            (418, 470, 812, 570),
            "RGBT 结果标准化",
            "convert_rgbt_results_to_motion_jsonl.py\nRGBT 输出 -> FrameDetections JSONL",
            "#4ade80",
        ),
        ((418, 590, 812, 650), "FrameDetections JSONL", "统一帧级检测数据契约", "#4ade80"),
    ]
    for rect, title, body, accent in standard_cards:
        draw_card(draw, rect, title, body, accent, label_font, small_font)

    tracking_cards = [
        ((918, 250, 1250, 355), "SimpleTrackManager", "完成 IoU 关联、track_id 分配、速度估计与历史维护。", "#f59e0b"),
        ((918, 385, 1250, 505), "build_motion_prediction_dataset.py", "按 session 分组，滑窗切片，生成 motion sample。", "#f59e0b"),
        ((918, 535, 1250, 615), "MotionPredictionSample JSONL", "形成 history + future + spatial_context + metadata。", "#f59e0b"),
    ]
    for rect, title, body, accent in tracking_cards:
        draw_card(draw, rect, title, body, accent, label_font, small_font)

    training_cards = [
        ((1358, 240, 1770, 340), "训练配置", "configs/*.yaml\n统一管理训练参数、数据路径和模型配置。", "#c084fc"),
        (
            (1358, 365, 1770, 475),
            "训练数据集",
            "MotionPredictionDataset\n加载样本，编码 history、quality、spatial 与 target。",
            "#c084fc",
        ),
        (
            (1358, 500, 1770, 640),
            "时空融合预测器",
            "TransformerFusionPredictor\nTransformer 时序 + 空间与质量分支，门控融合后输出轨迹、速度与不确定度。",
            "#c084fc",
        ),
        (
            (1358, 665, 1770, 760),
            "训练主脚本",
            "train_motion_predictor.py\n执行训练、评估、日志记录与 checkpoint 保存。",
            "#c084fc",
        ),
    ]
    for rect, title, body, accent in training_cards:
        draw_card(draw, rect, title, body, accent, label_font, small_font)

    output_cards = [
        ((1878, 240, 2290, 330), "best.pt / last.pt", "训练得到的模型权重，可用于恢复和推理。", "#94a3b8"),
        ((1878, 355, 2290, 455), "metrics.jsonl / metrics.csv", "记录 ADE、FDE、速度误差和 RMSE 等指标。", "#94a3b8"),
        ((1878, 480, 2290, 580), "training.log / summary", "保存运行信息、训练过程与阶段性结果。", "#94a3b8"),
        ((1878, 605, 2290, 695), "预览视频与效果视频", "用于汇报、演示和定性验证。", "#94a3b8"),
    ]
    for rect, title, body, accent in output_cards:
        draw_card(draw, rect, title, body, accent, label_font, small_font)

    draw_group(
        draw,
        bottom_rect,
        "6. 典型使用方式",
        "#334155",
        "下方卡片展示当前系统的典型用法与演示入口，不再使用箭头表示依赖关系。",
        section_font,
        small_font,
        fill="#f8fafc",
        outline="#d8dee9",
    )

    bottom_cards = {
        "demo": ((90, 930, 520, 1115), "A. 样本级预测演示", "MotionPredictionSample JSONL + checkpoint\n-> demo_motion_predictor.py\n-> 输出 future points、velocities、fusion weights"),
        "effect": ((600, 930, 1220, 1115), "B. 视频级效果渲染", "原始视频 -> Ultralytics YOLO -> SimpleTrackManager\n-> 编码预测器输入 -> TransformerFusionPredictor\n-> 绘制未来轨迹 -> 生成效果视频"),
        "kitti": ((1300, 930, 1760, 1115), "C. KITTI 预览渲染", "KITTI 标注 -> generate_kitti_preview_video.py\n-> GT 框与轨迹尾迹\n-> 生成预览视频"),
        "serving": ((1840, 930, 2270, 1115), "Serving 说明", "`src/serving` 当前仅作为预留目录，尚未进入主流程。"),
    }
    for rect, title, body in bottom_cards.values():
        draw_card(draw, rect, title, body, "#64748b", label_font, small_font)

    draw_arrow(draw, (318, 455), (418, 455), "输入接入", 368, 430, small_font)
    draw_arrow(draw, (812, 612), (918, 612), "统一帧级数据", 865, 587, small_font)
    draw_arrow(draw, (1250, 620), (1358, 620), "监督样本", 1304, 595, small_font)
    draw_arrow(draw, (1770, 650), (1878, 650), "训练产物", 1824, 625, small_font)

    draw_wrapped_text(
        draw,
        60,
        1220,
        "当前实现重点：统一数据契约、轻量跟踪、运动样本构建、训练闭环，以及基于视频的定性展示。",
        small_font,
        max_width=2200,
        fill=MUTED,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(OUTPUT_PATH)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
