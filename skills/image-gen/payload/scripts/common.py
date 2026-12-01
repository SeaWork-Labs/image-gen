"""跨厂商共享的媒体文件下载工具。"""

from __future__ import annotations

import time
import math
import base64
import mimetypes
import os
import argparse
import urllib.error
import urllib.request
from pathlib import Path


# 社交平台常用别名到宽高比的通用映射，供不同图像服务复用。
RATIO_ALIASES = {
    "gzh": "2.35:1",
    "gongzhonghao": "2.35:1",
    "wechat": "2.35:1",
    "公众号": "2.35:1",
    "xhs": "3:4",
    "xiaohongshu": "3:4",
    "小红书": "3:4",
    "dy": "9:16",
    "douyin": "9:16",
    "抖音": "9:16",
    "bili": "16:9",
    "bilibili": "16:9",
    "b站": "16:9",
    "wb": "16:9",
    "weibo": "16:9",
    "微博": "16:9",
    "sq": "1:1",
    "square": "1:1",
}


def add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    size_type=None,
    ratio_type=None,
    size_help: str = "尺寸：宽x高或模型支持的分辨率档位",
    size_default=None,
    ratio_default=None,
    image_action: str = "append",
    image_dest: str | None = None,
    model_default=None,
    model_choices=None,
    model_help: str = "使用的图像模型",
    include_model: bool = False,
    count_default: int = 1,
    count_choices=None,
    include_count: bool = False,
    include_seed: bool = False,
) -> None:
    """注册跨 provider 的标准提示词、模型、数量、种子、尺寸与文件参数。"""
    parser.add_argument(
        "-p", "--prompt", required=True,
        help="描述主体、动作、场景和视觉风格的提示词；文字内容请明确写出",
    )
    dimension_group = parser.add_mutually_exclusive_group()
    dimension_group.add_argument(
        "-s", "--size", type=size_type, default=size_default, help=size_help
    )
    dimension_group.add_argument(
        "-r", "--ratio", type=ratio_type or parse_ratio, default=ratio_default,
        help=(
            "按宽高比生成；接受 W:H、W/H 或单个宽度数值（如 16:9、16/9、2.35）。"
            "平台别名：gzh/wechat/公众号=2.35:1，xhs/xiaohongshu/小红书=3:4，"
            "dy/douyin/抖音=9:16，bili/bilibili/b站=16:9，"
            "wb/weibo/微博=16:9，sq/square=1:1。"
            "脚本会按目标比例换算或提交尺寸，实际像素受模型限制；与 -s 互斥。"
        ),
    )
    parser.add_argument(
        "-o", "--output-dir", default="",
        help="生成图片的保存目录；默认当前工作目录下的 output/images/，同名文件会追加编号避免覆盖",
    )
    parser.add_argument(
        "-i", "--image", action=image_action, dest=image_dest, default=None,
        help=(
            "参考图片的本地路径或可访问 URL，用于图生图/主体参考；"
            "可重复传入多张，但具体数量和格式受模型接口限制"
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只解析并打印最终请求配置，不调用生成 API，也不会生成图片",
    )
    if include_model:
        parser.add_argument(
            "-m", "--model", default=model_default, choices=model_choices, help=model_help
        )
    if include_count:
        parser.add_argument(
            "--count", type=int, default=count_default, choices=count_choices,
            help="单次请求生成的图片数量；允许范围由所选模型决定",
        )
    if include_seed:
        parser.add_argument(
            "--seed", type=int, default=None,
            help="随机种子；相同模型、提示词和参数下便于复现实验结果，但不保证像素完全一致",
        )


def _load_dotenv(path: str) -> None:
    """加载简单 KEY=VALUE 环境文件，且不覆盖已有进程环境变量。"""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def load_skill_dotenv() -> None:
    """从 scripts 的父目录读取本 Skill 共用的可选 .env 文件。"""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    _load_dotenv(str(env_path))


def parse_ratio(value: str) -> float:
    """解析宽高比和平台别名，返回校验后的宽高比浮点数。"""
    normalized = value.strip().lower()
    normalized = RATIO_ALIASES.get(normalized, normalized)
    try:
        if ":" in normalized:
            first, second = normalized.split(":", 1)
        elif "/" in normalized:
            first, second = normalized.split("/", 1)
        else:
            first, second = normalized, "1"
        first, second = float(first), float(second)
    except ValueError as error:
        raise ValueError(f"比例无效: {value}。请使用 2.35:1、16:9、9:16、1:1 或平台别名") from error
    if not math.isfinite(first) or not math.isfinite(second) or first <= 0 or second <= 0:
        raise ValueError("比例必须为正数")
    ratio = first / second
    if not math.isfinite(ratio) or not 1 / 16 <= ratio <= 16:
        raise ValueError(f"比例 {ratio:.4f} 超出范围 [1/16, 16]")
    return ratio


def to_image_ref(path_or_url: str, encoding: str) -> str:
    """校验参考图来源，并按调用方指定格式编码本地图片。"""
    if path_or_url.startswith(("http://", "https://", "data:")):
        return path_or_url
    if not os.path.isfile(path_or_url):
        raise FileNotFoundError(f"参考图不存在: {path_or_url}")
    if encoding == "base64":
        mime = mimetypes.guess_type(path_or_url)[0] or "image/png"
        with open(path_or_url, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    if encoding == "path":
        return os.path.abspath(path_or_url)
    else:
        raise ValueError(f"不支持的本地参考图编码方式: {encoding}")


def _safe_name(value: str, max_length: int | None = None) -> str:
    """将任意文本片段转换为安全文件名字符，可选限制长度。"""
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    if max_length is not None:
        cleaned = cleaned[:max_length].strip("._-")
    return cleaned or "image"


def next_output_path(
    output_dir: str,
    prompt: str,
    index: int,
    extension: str,
    provider: str,
    max_prompt_length: int | None = None,
) -> str:
    """按厂商前缀生成唯一输出路径，不覆盖已有文件。"""
    safe_prompt = _safe_name(prompt[:40], max_prompt_length)
    stem = f"{provider}_{safe_prompt}_{index}"
    candidate = os.path.join(output_dir, f"{stem}.{extension}")
    suffix = 2
    while os.path.exists(candidate):
        candidate = os.path.join(output_dir, f"{stem}_{suffix}.{extension}")
        suffix += 1
    return candidate


def download(url: str, destination: str) -> None:
    """下载生成结果并对临时网络错误进行有限重试。"""
    last_error = None
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, destination)
            return
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(1 + attempt)
    raise RuntimeError(f"图片下载失败: {last_error}") from last_error

