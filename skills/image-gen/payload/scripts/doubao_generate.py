"""
豆包 Seedream 图片生成脚本
通过火山引擎豆包 API 生成图片，返回下载 URL。
支持文生图与图生图（--image 传入参考图，本地路径或 URL，可多张）。

零依赖：仅使用 Python 标准库（urllib/argparse/json 等），无第三方包。
"""

from __future__ import annotations  # 兼容 Python 3.8+

import os
import re
import sys
import json
import argparse
import struct
import urllib.error
import urllib.request

from common import add_common_arguments, download, load_skill_dotenv, next_output_path, parse_ratio, to_image_ref


API_URL = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
load_skill_dotenv()
API_KEY = os.getenv("VOLCENGINE_API_KEY") or os.getenv("DOUBAO_API_KEY")

# Seedream 5.0 Pro/Flash 自定义尺寸的像素范围来自官方 API 文档。
SUPPORTED_SIZES = [
    "1280x720", "1440x2560", "2000x2000", "2048x2048", "2560x1440",
    "2K", "1.5K", "1K",
]

# Pro/Flash 支持自定义尺寸、透明背景和图层拆分等功能。
LAYER_MODELS = ("doubao-seedream-5-0-pro-", "doubao-seedream-5-0-flash-")
MAX_CUSTOM_PIXELS = int(2048 * 2048 * 1.1025)


def _check_size_for_model(size: str, model: str) -> str | None:
    """校验 Pro/Flash 的像素范围与宽高比；分辨率档位由模型自行决定画布形状。"""
    if size in ("1K", "1.5K", "2K"):
        return None
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", size)
    if not m:
        return None
    total = int(m.group(1)) * int(m.group(2))
    if model.startswith(LAYER_MODELS):
        if not 921_600 <= total <= MAX_CUSTOM_PIXELS:
            return f"Seedream 5.0 Pro/Flash 的自定义尺寸像素范围为 921,600–{MAX_CUSTOM_PIXELS:,}；{size} 为 {total:,} 像素"
        if max(int(m.group(1)), int(m.group(2))) > 2048:
            return f"Seedream 5.0 Pro/Flash 的自定义尺寸单边不能超过 2048 像素；当前尺寸为 {size}"
        if not 1 / 16 <= int(m.group(1)) / int(m.group(2)) <= 16:
            return f"Seedream 5.0 Pro/Flash 的宽高比范围为 [1/16, 16]；当前尺寸为 {size}"
    return None


def _is_transparent_png(path_or_url: str) -> bool:
    """检查本地 PNG 是否有 Alpha 通道；远程图交由 API 校验实际内容。"""
    if path_or_url.startswith(("http://", "https://", "data:")):
        return True
    try:
        with open(path_or_url, "rb") as image_file:
            header = image_file.read(26)
        return header[:8] == b"\x89PNG\r\n\x1a\n" and header[25] in (4, 6)
    except OSError:
        return False


def _validate_model(model: str) -> None:
    """限制主脚本只调用仍在维护的 Seedream 5.0 Pro/Flash 系列。"""
    if not model.startswith(LAYER_MODELS):
        raise ValueError("主脚本仅支持 Seedream 5.0 Pro/Flash；Seedream 4.0 请运行 scripts/doubao_generate_v4.py")


def _validate_size(value: str) -> str:
    """校验尺寸参数：预设档位（2K/4K/2000x2000 等）或自定义 宽x高。

    具体模型的像素范围由 _check_size_for_model 在模型确定后执行。
    """
    if value in SUPPORTED_SIZES:
        return value
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", value)
    if not m:
        raise argparse.ArgumentTypeError(
            f"size 无效: {value}。请用预设 {'/'.join(SUPPORTED_SIZES)}，或自定义 宽x高（如 3070x1306）"
        )
    w, h = int(m.group(1)), int(m.group(2))
    if not (1 / 16 <= w / h <= 16):
        raise argparse.ArgumentTypeError(f"size 宽高比 {w}/{h} 超出范围 [1/16, 16]")
    return value


def _size_from_ratio(ratio: float, model: str) -> str:
    """按目标比例计算偶数边长，并将 Pro/Flash 尺寸限制在官方像素区间内。"""
    constrained = model.startswith(LAYER_MODELS)
    target = 4_000_000 if constrained else 5_000_000
    if constrained:
        target = min(target, MAX_CUSTOM_PIXELS, max(921_600, int(MAX_CUSTOM_PIXELS / max(ratio, 1 / ratio))))
    h = int(round((target / ratio) ** 0.5))
    if h % 2:
        h += 1
    w = int(round(ratio * h))
    if w % 2:
        w += 1
    # 兜底：Pro/Flash 受自定义尺寸最大像素限制，其余模型避免过度假定硬性边界。
    while w * h < 921_600:
        h += 2
        w = int(round(ratio * h))
        if w % 2:
            w += 1
    while constrained and (w * h > MAX_CUSTOM_PIXELS or max(w, h) > 2048):
        h -= 2
        w = int(round(ratio * h))
        if w % 2:
            w += 1
    if constrained and w * h < 921_600:
        raise ValueError(f"比例 {ratio:.4g} 在 Seedream 5.0 Pro/Flash 的像素范围内无法生成；请改用 1K/1.5K/2K 档位")
    return f"{w}x{h}"


def _api_error(resp: dict) -> str:
    err = resp.get("error", {})
    return err.get("message", json.dumps(resp, ensure_ascii=False))


# 模型别名快捷参数
MODEL_ALIASES = {
    "default": "doubao-seedream-5-0-flash-260915",
    "flash": "doubao-seedream-5-0-flash-260915",
    "pro": "doubao-seedream-5-0-pro-260628",
}

# 输出格式 → 文件扩展名
FMT_EXT = {"jpeg": "jpg", "png": "png"}


def generate(prompt: str, size: str = "2000x2000", model: str = "doubao-seedream-5-0-flash-260915",
             watermark: bool = False, output_dir: str = "output/images",
             images: list[str] | None = None, fmt: str = "jpeg", seed: int | None = None,
             background: str = "opaque", layer_decomposition: bool = False) -> list[str]:
    """调用豆包 API 生成图片，返回图片 URL 列表。images 传参考图（文生图时省略）。
    model 支持别名：default / flash / pro（见 MODEL_ALIASES），也支持完整的 Pro/Flash 模型 ID。
    fmt: jpeg/png；
    seed: 固定随机种子（可复现）。"""
    model = MODEL_ALIASES.get(model, model)  # 别名 → 完整 ID
    _validate_model(model)
    if not API_KEY:
        raise ValueError("未找到 API Key：请设置 VOLCENGINE_API_KEY（优先）或 DOUBAO_API_KEY，或在技能目录 .env 中配置")
    if layer_decomposition and not model.startswith(LAYER_MODELS):
        raise ValueError("图层拆分仅支持 Seedream 5.0 Pro/Flash")
    if background == "transparent":
        if not model.startswith(LAYER_MODELS):
            raise ValueError("透明背景仅支持 Seedream 5.0 Pro/Flash")
        if not images or len(images) != 1:
            raise ValueError("透明背景仅支持单张带透明通道的参考图生图")
        if fmt == "jpeg":
            raise ValueError("透明背景输出必须使用 PNG：请添加 -f png")
        if not _is_transparent_png(images[0]):
            raise ValueError("透明背景图生图需要带 Alpha 通道的 PNG 参考图")

    payload = {
        "model": model,
        "prompt": prompt,
        "response_format": "url",
        "size": size,
        "stream": False,
        "watermark": watermark,
    }
    payload["output_format"] = fmt
    if seed is not None:
        payload["seed"] = seed
    if images:
        payload["image"] = [to_image_ref(i, encoding="base64") for i in images]
    if background != "opaque":
        payload["background"] = background
    if layer_decomposition:
        payload["layer_decomposition"] = True

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise RuntimeError(f"API 请求失败 (HTTP {e.code}): {body}") from e
    except Exception as e:
        raise RuntimeError(f"网络请求失败: {e}") from e

    if "error" in data:
        raise RuntimeError(_api_error(data))

    urls = []
    for item in data.get("data", []):
        urls.append(str(item.get("url", "")))

    if not urls:
        raise RuntimeError(f"API 未返回图片 URL，响应: {json.dumps(data, ensure_ascii=False)[:500]}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        ext = FMT_EXT.get(fmt, "png")
        for i, url in enumerate(urls):
            fname = next_output_path(output_dir, prompt, i + 1, ext, "doubao")
            download(url, fname)
            urls[i] = fname  # replace URL with local path

    return urls


def main():
    parser = argparse.ArgumentParser(description="豆包 Seedream 图片生成")
    add_common_arguments(
        parser,
        size_type=_validate_size,
        size_help="尺寸：1K/1.5K/2K 档位或自定义 宽x高（如 2000x2000）",
        size_default=None,
        include_model=True,
        model_default="default",
        model_help="模型：default/flash（Seedream 5.0 Flash）/ pro（Seedream 5.0 Pro）/ 或完整的 Pro、Flash 模型 ID",
        include_seed=True,
    )
    parser.add_argument("-f", "--format", default="jpeg", choices=["jpeg", "png"],
                        help="输出格式：jpeg（默认，文件小）/ png（无损；透明背景必须使用 PNG）")
    parser.add_argument("--watermark", action="store_true", default=False)
    parser.add_argument("--background", choices=["opaque", "transparent"], default="opaque",
                        help="背景模式：透明仅限 Pro/Flash + 单张透明 PNG 参考图 + -f png")
    parser.add_argument("--layer-decomposition", action="store_true",
                        help="请求 Pro/Flash 将图片拆为底图与独立图层")
    args = parser.parse_args()

    # 模型别名 → 完整 ID（dry-run 也显示真实模型）
    args.model = MODEL_ALIASES.get(args.model, args.model)
    try:
        _validate_model(args.model)
    except ValueError as error:
        print(json.dumps({"success": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)

    # 尺寸解析：-r 比例 → 计算尺寸；都没有 → 默认 2000x2000（1:1）
    if args.ratio is not None:
        args.size = _size_from_ratio(args.ratio, args.model)
    if args.size is None:
        args.size = "2000x2000"

    # 尺寸下限校验：主脚本只接受 Seedream 5.0 系列
    size_err = _check_size_for_model(args.size, args.model)
    if size_err:
        print(json.dumps({"success": False, "error": size_err}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)

    # 默认输出到当前工作目录（cwd）下的 output/images/——通用约定，不依赖任何本机特定路径
    if not args.output_dir:
        args.output_dir = os.path.join(os.getcwd(), "output", "images")

    if args.dry_run:
        out = {
            "model": args.model, "prompt": args.prompt,
            "size": args.size, "format": args.format, "seed": args.seed,
            "watermark": args.watermark,
            "background": args.background,
            "layer_decomposition": args.layer_decomposition,
            "images": args.image or [], "output_dir": args.output_dir
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    try:
        urls = generate(args.prompt, args.size, args.model, args.watermark,
                        args.output_dir, args.image, args.format, args.seed,
                        args.background, args.layer_decomposition)
        res = {"success": True, "files": urls}
        print(json.dumps(res, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
