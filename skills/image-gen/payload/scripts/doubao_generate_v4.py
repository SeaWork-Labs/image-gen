"""
豆包 Seedream 4.0 图片生成脚本。

这是独立的兼容脚本，仅处理 4.0 的基础文生图、图生图和尺寸比例参数。
4.0 接口固定输出 JPEG，不复用主脚本的 5.0 专属参数。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from common import add_common_arguments, download, load_skill_dotenv, next_output_path, parse_ratio, to_image_ref


API_URL = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
load_skill_dotenv()
API_KEY = os.getenv("VOLCENGINE_API_KEY") or os.getenv("DOUBAO_API_KEY")


MODEL = "doubao-seedream-4-0-250828"
MIN_PIXELS = 921_600


def _validate_size(value: str) -> str:
    """校验 4.0 的尺寸格式、比例和最小像素数。"""
    if value in {"2K", "4K"}:
        return value
    parts = value.split("x", 1)
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError("尺寸必须是 宽x高，例如 1024x1024 或 1280x720")
    width, height = (int(part) for part in parts)
    pixels = width * height
    if not 1 / 16 <= width / height <= 16:
        raise argparse.ArgumentTypeError("尺寸宽高比必须在 1/16 到 16 之间")
    if pixels < MIN_PIXELS:
        raise argparse.ArgumentTypeError(
            f"Seedream 4.0 至少需要 {MIN_PIXELS:,} 像素，当前为 {pixels:,}"
        )
    return value


def _size_from_ratio(ratio: float) -> str:
    """按比例计算接近 100 万像素的 4.0 尺寸。"""
    target = 1_000_000
    height = int(round((target / ratio) ** 0.5))
    width = int(round(ratio * height))
    if width * height < MIN_PIXELS:
        height += 2
        width = int(round(ratio * height))
    return f"{width}x{height}"


def generate(prompt: str, size: str, watermark: bool, output_dir: str,
             images: list[str] | None = None) -> list[str]:
    """调用 4.0 API 并将返回的 JPEG 下载到本地。"""
    if not API_KEY:
        raise ValueError("未找到 API Key：请设置 VOLCENGINE_API_KEY（优先）或 DOUBAO_API_KEY，或在技能目录 .env 中配置")

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": size,
        "stream": False,
        "watermark": watermark,
    }
    if images:
        payload["image"] = [to_image_ref(image, encoding="base64") for image in images]

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"API 请求失败 (HTTP {error.code}): {error.read().decode('utf-8')}") from error
    except Exception as error:
        raise RuntimeError(f"网络请求失败: {error}") from error

    if "error" in data:
        raise RuntimeError(json.dumps(data["error"], ensure_ascii=False))
    urls = [str(item.get("url", "")) for item in data.get("data", [])]
    if not urls:
        raise RuntimeError(f"API 未返回图片 URL，响应: {json.dumps(data, ensure_ascii=False)[:500]}")

    os.makedirs(output_dir, exist_ok=True)
    files = []
    for index, url in enumerate(urls, start=1):
        destination = next_output_path(output_dir, prompt, index, "jpg", "doubao")
        download(url, destination)
        files.append(destination)
    return files


def main() -> None:
    """解析 4.0 专属参数并执行生成。"""
    parser = argparse.ArgumentParser(description="豆包 Seedream 4.0 图片生成")
    add_common_arguments(
        parser,
        size_type=_validate_size,
        size_help="尺寸：宽x高、2K 或 4K",
        size_default=None,
    )
    parser.add_argument("--watermark", action="store_true", help="开启水印")
    args = parser.parse_args()

    size = _size_from_ratio(args.ratio) if args.ratio is not None else (args.size or "1024x1024")
    output_dir = args.output_dir or os.path.join(os.getcwd(), "output", "images")
    if args.dry_run:
        print(json.dumps({
            "model": MODEL,
            "prompt": args.prompt,
            "size": size,
            "format": "jpeg",
            "watermark": args.watermark,
            "images": args.image or [],
            "output_dir": output_dir,
        }, ensure_ascii=False, indent=2))
        return

    try:
        files = generate(args.prompt, size, args.watermark, output_dir, args.image)
        print(json.dumps({"success": True, "files": files}, ensure_ascii=False))
    except Exception as error:
        print(json.dumps({"success": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
