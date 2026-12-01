"""调用 MiniMax Image-01 图像生成 API，支持文生图与单张在线参考图。"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

from common import (
    download,
    load_skill_dotenv,
    next_output_path,
    parse_ratio,
    add_common_arguments,
)


API_URL = "https://api.minimax.cn/v1/image_generation"
SUPPORTED_RATIOS = {
    "1:1", "16:9", "4:3", "3:2", "2:3", "3:4", "9:16", "21:9",
}
SUPPORTED_MODELS = {"image-01", "image-01-live"}


def _load_skill_env() -> None:
    """加载本 Skill 共用的 .env，MiniMax Key 由调用逻辑独立读取。"""
    load_skill_dotenv()


def _validate_reference(reference_url: str | None) -> None:
    """MiniMax 当前图生图字段接收网络图片地址，本地文件需先自行托管。"""
    if reference_url and not reference_url.startswith(("https://", "http://")):
        raise ValueError("MiniMax 参考图目前要求可访问的 http(s) 图片 URL；本地路径不能直接作为 subject_reference")


def build_payload(
    prompt: str,
    ratio: str,
    model: str,
    count: int,
    seed: int | None = None,
    reference_url: str | None = None,
    prompt_optimizer: bool = False,
) -> dict:
    """构造 MiniMax 请求，并在提交前校验 provider 专属限制。"""
    if not prompt.strip():
        raise ValueError("提示词不能为空")
    if len(prompt) > 1500:
        raise ValueError("MiniMax Image API 提示词最长 1500 字符")
    try:
        normalized_ratio = _normalize_ratio(ratio)
    except ValueError as error:
        raise ValueError(f"不支持的比例 {ratio}；可选：{', '.join(sorted(SUPPORTED_RATIOS))} 及平台别名") from error
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型 {model}；可选：{', '.join(sorted(SUPPORTED_MODELS))}")
    if model == "image-01-live" and normalized_ratio == "21:9":
        raise ValueError("MiniMax image-01-live 不支持 21:9；请改用其他比例")
    if not 1 <= count <= 9:
        raise ValueError("单次生成数量必须在 1 到 9 之间")
    _validate_reference(reference_url)

    payload = {
        "model": model,
        "prompt": prompt,
        "aspect_ratio": normalized_ratio,
        "response_format": "url",
        "n": count,
        "prompt_optimizer": prompt_optimizer,
        "aigc_watermark": False,
    }
    if seed is not None:
        payload["seed"] = seed
    if reference_url:
        payload["subject_reference"] = [{"type": "character", "image_file": reference_url}]
    return payload


def _normalize_ratio(value: str) -> str:
    """把数字比例与通用平台别名转成 MiniMax 接口支持的标准比例字符串。"""
    ratio = parse_ratio(value)
    for supported_ratio in SUPPORTED_RATIOS:
        if abs(parse_ratio(supported_ratio) - ratio) < 0.0001:
            return supported_ratio
    raise ValueError(f"MiniMax 不支持宽高比 {value}")


def generate(payload: dict, output_dir: str) -> list[str]:
    """提交 MiniMax 请求，下载返回图片并返回本地文件路径。"""
    api_key = os.environ.get("MINI_MAX_API_KEY")
    if not api_key:
        raise ValueError("未找到 MiniMax API Key：请设置 MINI_MAX_API_KEY 或在技能目录 .env 中配置")

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MiniMax API 请求失败 (HTTP {error.code}): {body}") from error
    except Exception as error:
        raise RuntimeError(f"MiniMax 网络请求失败: {error}") from error

    base_resp = result.get("base_resp", {})
    if base_resp.get("status_code", 0) != 0:
        raise RuntimeError(f"MiniMax API 返回错误: {base_resp.get('status_msg', json.dumps(base_resp, ensure_ascii=False))}")

    data = result.get("data", {})
    urls = data.get("image_urls") or []
    if not urls and data.get("image_base64"):
        os.makedirs(output_dir, exist_ok=True)
        files = []
        for index, image_data in enumerate(data["image_base64"], start=1):
            destination = next_output_path(
                output_dir, payload["prompt"], index, "jpg", "minimax", 48
            )
            with open(destination, "wb") as image_file:
                image_file.write(base64.b64decode(image_data))
            files.append(destination)
        if files:
            return files

    if not urls:
        raise RuntimeError(f"MiniMax API 未返回图片，响应: {json.dumps(result, ensure_ascii=False)[:800]}")

    os.makedirs(output_dir, exist_ok=True)
    files = []
    for index, image_url in enumerate(urls, start=1):
        destination = next_output_path(
            output_dir, payload["prompt"], index, "jpg", "minimax", 48
        )
        download(image_url, destination)
        files.append(destination)
    return files


def main() -> None:
    """解析命令行参数，支持 dry-run 检查和 MiniMax 生图。"""
    _load_skill_env()
    parser = argparse.ArgumentParser(description="MiniMax Image-01 图片生成")
    add_common_arguments(
        parser,
        size_type=str,
        size_help="像素尺寸；MiniMax Image-01 当前仅支持宽高比，传入尺寸将提示不支持",
        ratio_type=str,
        ratio_default="1:1",
        image_action="store",
        image_dest="reference_url",
        include_model=True,
        model_default="image-01",
        model_choices=sorted(SUPPORTED_MODELS),
        model_help="MiniMax 图像模型",
        include_count=True,
        count_default=1,
        count_choices=range(1, 10),
        include_seed=True,
    )
    parser.add_argument("--prompt-optimizer", action="store_true", help="启用 MiniMax 提示词优化")
    args = parser.parse_args()
    if not args.output_dir:
        args.output_dir = os.path.join(os.getcwd(), "output", "images")

    try:
        if args.size is not None:
            raise ValueError("MiniMax Image-01 暂不支持自定义像素尺寸；请使用 -r 指定宽高比")
        payload = build_payload(
            args.prompt,
            args.ratio,
            args.model,
            args.count,
            args.seed,
            args.reference_url,
            args.prompt_optimizer,
        )
        if args.dry_run:
            print(json.dumps({"provider": "minimax", "payload": payload, "output_dir": args.output_dir}, ensure_ascii=False, indent=2))
            return
        files = generate(payload, args.output_dir)
        print(json.dumps({"success": True, "provider": "minimax", "files": files}, ensure_ascii=False))
    except Exception as error:
        print(json.dumps({"success": False, "provider": "minimax", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
