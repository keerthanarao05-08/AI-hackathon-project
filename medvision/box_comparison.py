"""Local comparison of predicted boxes with explicitly supplied annotations."""
import json
import math

from PIL import ImageDraw, ImageFont

MAX_ANNOTATION_BYTES = 1024 * 1024


def _box(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Each box must contain four pixel coordinates.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in value):
        raise ValueError("Box coordinates must be finite numbers.")
    x1, y1, x2, y2 = map(float, value)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Boxes must have positive area and lie inside the image.")
    return [x1, y1, x2, y2]


def parse_reference(raw, image_sha256, image_size):
    """Require an explicit image identity, coordinate system and fracture labels."""
    if len(raw) > MAX_ANNOTATION_BYTES:
        raise ValueError("Annotation file exceeds 1 MB.")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Choose a valid JSON annotation file.") from None
    width, height = image_size
    if not isinstance(data, dict) or data.get("coordinate_format") != "xyxy_pixels":
        raise ValueError("Use coordinate_format xyxy_pixels.")
    if (data.get("image_sha256") != image_sha256 or data.get("width") != width
            or data.get("height") != height):
        raise ValueError("Annotation image hash or dimensions do not match the upload.")
    boxes = data.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > 1000:
        raise ValueError("Provide a boxes list with at most 1000 entries.")
    result = []
    for item in boxes:
        if not isinstance(item, dict) or item.get("label") != "Fracture":
            raise ValueError("Each reference box must have the label Fracture.")
        result.append({"label": "Fracture", "box": _box(item.get("box"), width, height)})
    return result


def box_iou(a, b, image_size):
    """Intersection over union for xyxy pixel boxes in the same image."""
    width, height = image_size
    ax1, ay1, ax2, ay2 = _box(a, width, height)
    bx1, by1, bx2, by2 = _box(b, width, height)
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


def compare_boxes(predictions, references, image_size):
    """Best same-label reference per prediction. This is not a one-to-one evaluation."""
    rows = []
    for index, prediction in enumerate(predictions, 1):
        matches = [(box_iou(prediction["box"], ref["box"], image_size), j)
                   for j, ref in enumerate(references, 1) if ref["label"] == prediction["label"]]
        best_iou, ref_index = max(matches, key=lambda pair: pair[0]) if matches else (None, None)
        rows.append({"Prediction": index, "Model score": prediction["score"],
                     "Best reference": ref_index if best_iou and best_iou > 0 else None,
                     "Best IoU": best_iou, "Overlaps reference": bool(best_iou and best_iou > 0)})
    return rows


def draw_reference(image, references):
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()
    for index, ref in enumerate(references, 1):
        x1, y1, x2, y2 = ref["box"]
        draw.rectangle((x1, y1, x2, y2), outline="#ffb347", width=3)
        draw.text((x1, max(0, y1 - 14)), f"Ref {index}: {ref['label']}", font=font,
                  fill="black", stroke_width=1, stroke_fill="white")
    return output
