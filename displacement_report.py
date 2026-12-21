"""Sparse, reference-relative displacement measurements and portable reports."""

from __future__ import annotations

import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

DISPLACEMENT_UNITS = ("px", "mm", "cm", "m")
MIN_MATCHES = 6


def displacement_scale(unit: str, pixel_length: float, physical_length: float) -> float:
    if unit not in DISPLACEMENT_UNITS:
        raise ValueError("Unsupported displacement unit.")
    if unit == "px":
        return 1.0
    if not all(math.isfinite(v) and v > 0 for v in (pixel_length, physical_length)):
        raise ValueError("Calibration pixel length and physical length must be finite and positive.")
    scale = physical_length / pixel_length
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid calibration scale.")
    return scale


def measure_displacements(
    images: Sequence[np.ndarray],
    names: Sequence[str],
    ref_index: int,
    reference_mask: np.ndarray,
    valid_mask: np.ndarray,
    check_cancel: Callable[[], None] = lambda: None,
) -> list[dict]:
    """Measure full-resolution aligned images, never camera coarse shifts or previews."""
    if not images or len(images) != len(names) or not 0 <= ref_index < len(images):
        raise ValueError("Invalid displacement image sequence.")
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.015)
    ref_gray = cv2.cvtColor(images[ref_index], cv2.COLOR_BGR2GRAY)
    ref_points, ref_des = sift.detectAndCompute(ref_gray, reference_mask)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for index, (image, name) in enumerate(zip(images, names)):
        check_cancel()
        row = dict(
            name=name, is_ref=index == ref_index, status="insufficient_matches",
            matched_points=0, valid_points=0, dx_px=None, dy_px=None,
            displacement_px=None, p95_px=None,
        )
        if index == ref_index:
            row.update(status="reference", valid_points=len(ref_points))
            if len(ref_points) >= MIN_MATCHES:
                row.update(dx_px=0.0, dy_px=0.0, displacement_px=0.0, p95_px=0.0)
        elif ref_des is not None and len(ref_des) >= 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            points, des = sift.detectAndCompute(gray, valid_mask)
            if des is not None and len(des) >= 2:
                forward = matcher.knnMatch(ref_des, des, k=2)
                reverse = matcher.knnMatch(des, ref_des, k=2)
                back = {
                    pair[0].queryIdx: pair[0].trainIdx for pair in reverse
                    if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
                }
                matches = [
                    pair[0] for pair in forward
                    if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
                    and back.get(pair[0].trainIdx) == pair[0].queryIdx
                ]
                # SIFT may assign multiple orientations to the same spatial point.
                seen = set()
                vectors = []
                for match in matches:
                    start = ref_points[match.queryIdx].pt
                    key = tuple(round(v) for v in start)
                    if key not in seen:
                        seen.add(key)
                        vectors.append(np.subtract(points[match.trainIdx].pt, start))
                row["matched_points"] = len(vectors)
                if len(vectors) >= MIN_MATCHES:
                    delta = np.asarray(vectors, dtype=np.float64)
                    center = np.median(delta, axis=0)
                    residual = np.linalg.norm(delta - center, axis=1)
                    limit = max(3.0, 3.5 * 1.4826 * float(np.median(residual)))
                    delta = delta[residual <= limit]
                    row["valid_points"] = len(delta)
                    if len(delta) >= MIN_MATCHES:
                        dx, dy = np.median(delta, axis=0)
                        row.update(
                            status="ok" if len(delta) >= 10 else "low_confidence",
                            dx_px=float(dx), dy_px=float(dy),
                            displacement_px=float(np.hypot(dx, dy)),
                            p95_px=float(np.percentile(np.linalg.norm(delta, axis=1), 95)),
                        )
        rows.append(row)
    return rows


def _csv_name(value: str) -> str:
    # Keep file names inert when opened by spreadsheet applications.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def export_displacement_report(
    out_dir: Path, rows: list[dict], ref_index: int, mode: str,
    unit: str = "px", pixel_length: float = 0.0, physical_length: float = 0.0,
) -> dict[str, str]:
    scale = displacement_scale(unit, pixel_length, physical_length)
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration = {
        "unit": unit, "units_per_px": scale,
        "pixel_length": pixel_length if unit != "px" else None,
        "physical_length": physical_length if unit != "px" else None,
        "coordinate_space": "full_resolution_aligned_reference",
    }
    converted = []
    for source in rows:
        row = dict(source, unit=unit)
        for key in ("dx", "dy", "displacement", "p95"):
            value = source[key + "_px"]
            row[key] = value * scale if value is not None else None
        converted.append(row)
    payload = {
        "title": "位移测量报告",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference": rows[ref_index]["name"], "ref_index": ref_index, "mode": mode,
        "method": "Aligned full-resolution SIFT, mutual ratio 0.7, median/MAD filtering",
        "calibration": calibration, "frames": converted,
    }
    paths = {kind: str(out_dir / f"displacement_report.{kind}") for kind in ("html", "csv", "json")}
    Path(paths["json"]).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8",
    )
    columns = [
        "frame", "name", "is_ref", "status", "matched_points", "valid_points",
        "dx_px", "dy_px", "displacement_px", "p95_px", "unit",
        "dx", "dy", "displacement", "p95",
    ]
    with open(paths["csv"], "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(converted):
            writer.writerow(dict(row, frame=index + 1, name=_csv_name(row["name"])))
    status_labels = {
        "reference": "参考帧", "ok": "正常", "low_confidence": "有效点较少，需复核",
        "insufficient_matches": "无法测量：有效特征不足",
    }
    def number(value):
        return f"{value:.4f}" if value is not None else "—"

    body = []
    for index, row in enumerate(converted):
        cells = [
            str(index + 1), html.escape(row["name"]), status_labels[row["status"]],
            str(row["valid_points"]), *(number(row[k]) for k in ("dx", "dy", "displacement", "p95")),
            *(number(row[k]) for k in ("dx_px", "dy_px")),
        ]
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    scale_text = "未标定，使用像素位移。" if unit == "px" else (
        f"标定物体：{pixel_length:.8g} px = {physical_length:.8g} {unit}；"
        f"比例：{scale:.8g} {unit}/px。"
    )
    headers = [
        "序号", "图像", "状态", "有效点数", f"dx ({unit})", f"dy ({unit})",
        f"合位移 ({unit})", f"点位移 P95 ({unit})", "dx (px)", "dy (px)",
    ]
    document = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>位移测量报告</title>
<style>
body{{font:14px "Microsoft YaHei",sans-serif;color:#222;margin:32px}}
h1{{font-size:24px}}p{{line-height:1.7;overflow-wrap:anywhere}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{border:1px solid #bbb;padding:8px;text-align:right;overflow-wrap:anywhere}}
th{{background:#edf3f0}}td:nth-child(2),td:nth-child(3){{text-align:left;max-width:240px}}
@media print{{body{{margin:0}}thead{{display:table-header-group}}tr{{break-inside:avoid}}}}
</style><h1>位移测量报告</h1>
<p>生成时间：{html.escape(payload["generated_at"])}<br>
参考帧：{html.escape(payload["reference"])}<br>
配准模式：{html.escape(mode)}<br>位移单位：{unit}<br>{scale_text}</p>
<p>所有帧均相对于参考帧，坐标为原始分辨率的对齐参考图像，x 向右、y 向下。
在主体区排除屏蔽区和无效边界后提取 SIFT 特征，以双向匹配及离群点过滤估计主体的代表位移。
dx、dy 为有效点分量中位数，合位移为这两个中位数的向量长度，P95 为有效点位移长度的第 95 百分位。</p>
<table><thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
<tbody>{"".join(body)}</tbody></table>
<p>说明：至少需要 6 个有效匹配点；6–9 点需复核，无法测量的值留空，不代表零位移。
这是稀疏特征的二维图像平面位移估计，不是稠密 DIC、应变分析或三维物体位移。
物理长度必须在同分辨率的对齐参考图中标定；单一比例仅适用于与标定物体同平面、相近深度的区域，
存在透视或深度变化时不可视为精确的真实空间位移。</p></html>"""
    Path(paths["html"]).write_text(document, encoding="utf-8")
    return paths
