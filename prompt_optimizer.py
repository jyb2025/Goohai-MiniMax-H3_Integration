#只保留本地模型调用，精简云端模型API调用

from __future__ import annotations

import asyncio
import base64
from difflib import SequenceMatcher
import gc
import json
import platform
from pathlib import Path
import re
import struct
import sys
import threading
import urllib.request

from aiohttp import web
from server import PromptServer


DEFAULT_CONFIG = {
    "mode": "local",
    "read_media": True,
    "output_language": "中文",
    "local_model": "",
    "local_mmproj": "",
    "local_device": "cuda",
    "max_tokens": 4096,
    "auto_optimize": False,
}
_ROUTES_REGISTERED = False
_ACTIVE_REQUESTS: dict[str, asyncio.Task] = {}
_ACTIVE_CANCEL_EVENTS: dict[str, threading.Event] = {}
_ASYNC_OPTIMIZER_JOBS: dict[str, asyncio.Task] = {}
_GGUF_LOCK = threading.RLock()
_GGUF_MODEL = None
_GGUF_HANDLER = None
_GGUF_CONFIG: tuple[str, str, str] | None = None


def _llm_roots() -> list[Path]:
    # This package lives in ComfyUI/custom_nodes/<package>; keep the model
    # location deterministic for both desktop and hosted ComfyUI installs.
    # Linux paths are case-sensitive, while Windows paths are not. Hosted
    # users commonly create ``models/LLM`` instead of the documented
    # ``models/llm``; resolve the directory case-insensitively so both work.
    models_root = Path(__file__).resolve().parents[2] / "models"
    preferred = models_root / "llm"
    matching: list[Path] = []
    if models_root.is_dir():
        try:
            matching = sorted(
                (item for item in models_root.iterdir() if item.is_dir() and item.name.casefold() == "llm"),
                key=lambda item: (item.name != "llm", item.name),
            )
        except OSError:
            matching = []
    # Keep the canonical path when no matching directory has been created yet;
    # callers can still report an empty model list without raising.  When both
    # ``llm`` and ``LLM`` exist (common on hosted Linux instances), scan both.
    return matching or [preferred]


def _llm_root() -> Path:
    """Return the primary model root for backwards-compatible callers."""
    return _llm_roots()[0]


def _is_visual_model(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    text = json.dumps(config, ensure_ascii=False).lower()
    markers = (
        "qwen2-vl", "qwen2.5-vl", "qwen3-vl", "qwen-vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl",
        "vision", "visual", "gemma3", "gemma-3", "minicpm-v", "internvl",
    )
    if not any(marker in text for marker in markers):
        return False
    return any((path / name).exists() for name in ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json"))


def _is_mmproj(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and path.suffix.lower() == ".gguf" and any(
        marker in name for marker in ("mmproj", "mm-projector", "projector")
    )


_GGUF_PRECISION_SUFFIX = re.compile(
    r"(?:[-_.](?:q\d+(?:[_-][a-z0-9]+)*|iq\d+(?:[_-][a-z0-9]+)*|f16|f32|fp16|fp32|bf16))+$",
    re.IGNORECASE,
)


def _gguf_identity(name: str, *, projector: bool = False) -> str:
    stem = Path(name).stem
    if projector:
        # The projector marker can be a prefix ("mmproj-Qwen-Image-f16") or an
        # infix ("gemma-4-mmproj-F16"), so strip every occurrence before
        # comparing the projector identity against the main model identity.
        stem = re.sub(r"[-_. ]?(?:mmproj|mm-projector|projector)[-_. ]?", "-", stem, flags=re.IGNORECASE)
    stem = _GGUF_PRECISION_SUFFIX.sub("", stem)
    return re.sub(r"[^a-z0-9]+", "", stem.lower())


def _gguf_model_signature(name: str) -> tuple[str, str] | None:
    """Return a stable model family/version and parameter size from loose filenames."""
    normalized = Path(name).stem.lower().replace("_", "-")
    family = re.search(r"(qwen\s*-?\s*3(?:[.\-]?\d+)?(?:\s*-?\s*vl)?)", normalized)
    size = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*b(?![a-z])", normalized)
    if not family or not size:
        return None
    family_key = re.sub(r"[^a-z0-9]+", "", family.group(1))
    return family_key, f"{size.group(1)}b"


def _matching_mmproj(model_path: Path) -> list[Path]:
    identity = _gguf_identity(model_path.name)
    projectors = [
        path
        for root in _llm_roots() if root.is_dir()
        for path in root.rglob("*.gguf") if _is_mmproj(path)
    ]
    exact = [path for path in projectors if _gguf_identity(path.name, projector=True) == identity]
    if exact:
        return sorted(exact, key=lambda path: path.name.lower())
    # Projectors are commonly named only by model generation and parameter
    # size, while the main model may add UD, publisher or quantization tokens.
    # First keep only the same model/version/size, then choose the closest name.
    signature = _gguf_model_signature(model_path.name)
    compatible = [path for path in projectors if signature and _gguf_model_signature(path.name) == signature]
    pool = compatible or projectors
    scored = []
    for path in pool:
        candidate = _gguf_identity(path.name, projector=True)
        containment = 1 if identity in candidate or candidate in identity else 0
        ratio = SequenceMatcher(None, identity, candidate).ratio()
        scored.append(((containment, ratio), path))
    if not scored:
        return []
    best = max(score for score, _path in scored)
    # If no family/size match exists, stay conservative and reject weak names.
    if not compatible and best[0] == 0 and best[1] < 0.72:
        return []
    return sorted(
        [path for score, path in scored if score == best],
        key=lambda path: path.name.lower(),
    )


def _gguf_handler_name(path: Path) -> str | None:
    name = path.name.lower()
    if re.search(r"qwen[-_. ]?3[._-]?(?:5|6|8)", name):
        return "qwen35"
    if "qwen3-vl" in name or "qwen3vl" in name:
        return "qwen3vl"
    if "gemma4" in name or re.search(r"gemma[-_. ]?4", name):
        return "gemma4"
    if "gemma3" in name or re.search(r"gemma[-_. ]?3", name):
        return "gemma3"
    if re.search(r"muse[-_. ]?glimmer", name):
        return "muse_glimmer"
    return None


def _gguf_metadata(path: Path) -> dict:
    """Read GGUF key/value metadata only, without loading tensors."""
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            return {}
        version, = struct.unpack("<I", stream.read(4))
        _tensor_count, kv_count = struct.unpack("<QQ", stream.read(16))
        if version not in (2, 3):
            return {}

        def read_string() -> str:
            length, = struct.unpack("<Q", stream.read(8))
            return stream.read(length).decode("utf-8", "replace")

        def read_value(value_type: int):
            if value_type == 8:
                return read_string()
            if value_type == 9:
                element_type, = struct.unpack("<I", stream.read(4))
                count, = struct.unpack("<Q", stream.read(8))
                return [read_value(element_type) for _ in range(count)]
            fmt = formats.get(value_type)
            if fmt is None:
                raise ValueError(f"unsupported GGUF value type {value_type}")
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        result = {}
        for _ in range(kv_count):
            key = read_string()
            value_type, = struct.unpack("<I", stream.read(4))
            result[key] = read_value(value_type)
        return result


def _muse_glimmer_gguf_path() -> Path | None:
    for root in _llm_roots():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.gguf"), key=lambda item: str(item).lower()):
            if not _is_mmproj(path) and re.search(r"muse[-_. ]?glimmer", path.name, re.IGNORECASE):
                return path
    return None


def _muse_glimmer_handler(mmproj_path: str, verbose: bool = False, reasoning_effort: str = "low"):
    """Build a chat handler for Muse Glimmer 1.5 30B GGUF.

    llama-cpp-python has no dedicated Muse Glimmer handler, but the GGUF ships
    its own ``tokenizer.chat_template``. ``GenericMTMDChatHandler`` renders that
    template and converts media placeholders into MTMD markers; the Muse
    template emits ``<|patch|>`` for images, so register it as a known tag.

    The template defaults to reasoning_effort="xhigh" (512 thinking tokens)
    and rejects "none"; "low" (8 tokens) avoids long thought traces that would
    consume the whole max_tokens budget while staying valid for the template.
    """
    from llama_cpp.llama_multimodal import GenericMTMDChatHandler

    template = None
    main_gguf = _muse_glimmer_gguf_path()
    if main_gguf is not None:
        try:
            template = _gguf_metadata(main_gguf).get("tokenizer.chat_template")
        except Exception:
            template = None

    class MuseGlimmerChatHandler(GenericMTMDChatHandler):
        KNOWN_MEDIA_TAGS = [*GenericMTMDChatHandler.KNOWN_MEDIA_TAGS, "<|patch|>"]

        def _change_chat_template(self, new_template: str):
            import jinja2
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter

            # Muse Glimmer's embedded template uses {% generation %},
            # raise_exception(), strftime_now() and unescaped tojson; match
            # llama-cpp-python's own HuggingFace chat-template environment.
            environment = ImmutableSandboxedEnvironment(
                loader=jinja2.BaseLoader(),
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=[Jinja2ChatFormatter.IgnoreGenerationTags, jinja2.ext.loopcontrols],
            )
            environment.filters["tojson"] = Jinja2ChatFormatter.tojson
            environment.globals["raise_exception"] = Jinja2ChatFormatter.raise_exception
            environment.globals["strftime_now"] = Jinja2ChatFormatter.strftime_now
            self.chat_template = environment.from_string(new_template)

    handler = MuseGlimmerChatHandler(
        chat_format=template,
        mmproj_path=mmproj_path,
        verbose=verbose,
        extra_template_arguments={"reasoning_effort": reasoning_effort},
    )
    if template is None:
        # Let GenericMTMDChatHandler resolve the embedded template from the Llama instance.
        handler.chat_format = None
        handler._template_initialized = False
    return handler


def _clean_muse_glimmer_output(text: str) -> str:
    """Strip Muse Glimmer control tokens and any internal self-reasoning turn."""
    value = str(text or "")
    user_marker = "<|start|>assistant to=user<|message|>"
    if user_marker in value:
        value = value.rsplit(user_marker, 1)[1]
    return re.sub(r"<\|[^|>]*\|>", "", value).strip()


# GGUF handler key -> (chat handler class or factory, projector keyword, extra kwargs).
# The projector keyword differs per handler: the Qwen handlers take the legacy
# `clip_model_path` alias, the MTMD-based Gemma/Muse handlers take `mmproj_path`.
# `enable_thinking` must stay off on Gemma 3 and on the thinking-capable Gemma 4
# checkpoints, otherwise the model spends the answer inside its thought channel.
# Muse Glimmer 1.5 30B uses its embedded chat template via a factory handler.
_GGUF_HANDLERS: dict[str, tuple[object, str, dict]] = {
    "qwen35": ("Qwen35ChatHandler", "clip_model_path", {"enable_thinking": False}),
    "qwen3vl": ("Qwen3VLChatHandler", "clip_model_path", {"force_reasoning": False}),
    "gemma3": ("Gemma3ChatHandler", "mmproj_path", {}),
    "gemma4": ("Gemma4ChatHandler", "mmproj_path", {"enable_thinking": False}),
    "muse_glimmer": (_muse_glimmer_handler, "mmproj_path", {}),
}


def _model_records(paths: list[tuple[Path, Path]]) -> list[tuple[Path, Path, str]]:
    """Assign stable relative IDs, qualifying only cross-root name collisions."""
    counts: dict[str, int] = {}
    for root, path in paths:
        relative = path.relative_to(root).as_posix()
        counts[relative.casefold()] = counts.get(relative.casefold(), 0) + 1
    return [
        (
            root,
            path,
            f"{root.name}/{relative}" if counts[relative.casefold()] > 1 else relative,
        )
        for root, path in paths
        for relative in (path.relative_to(root).as_posix(),)
    ]


def _scan_visual_models() -> list[dict]:
    result = []
    roots = _llm_roots()
    transformer_paths = []
    gguf_paths = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
            if _is_visual_model(path):
                transformer_paths.append((root, path))
        for path in sorted(root.rglob("*.gguf"), key=lambda item: str(item).lower()):
            if not _is_mmproj(path) and _gguf_handler_name(path) is not None:
                gguf_paths.append((root, path))
    for _root, path, relative in _model_records(transformer_paths):
        result.append({"name": path.name, "path": str(path), "relative_path": relative, "format": "transformers"})
    mmproj_by_path = {str(Path(item["path"]).absolute()): item["relative_path"] for item in _scan_mmproj_models()}
    for _root, path, relative in _model_records(gguf_paths):
        candidate_names = [
            mmproj_by_path[str(candidate.absolute())]
            for candidate in _matching_mmproj(path)
            if str(candidate.absolute()) in mmproj_by_path
        ]
        result.append({
            "name": path.name,
            "path": str(path),
            "relative_path": relative,
            "format": "gguf",
            "mmproj_candidates": candidate_names,
        })
    return result


def _scan_mmproj_models() -> list[dict]:
    paths = []
    for root in _llm_roots():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.gguf"), key=lambda item: str(item).lower()):
            if _is_mmproj(path):
                paths.append((root, path))
    return [
        {"name": path.name, "path": str(path), "relative_path": relative}
        for _root, path, relative in _model_records(paths)
    ]


def _find_visual_model(selected: str) -> dict | None:
    return next((item for item in _scan_visual_models() if item["relative_path"] == selected), None)


def _normalize_config(data: dict | None) -> dict:
    current = DEFAULT_CONFIG
    data = data if isinstance(data, dict) else {}
    try:
        max_tokens = int(data.get("max_tokens", current.get("max_tokens", 4096)))
    except (TypeError, ValueError):
        max_tokens = 4096
    max_tokens = max(512, min(8192, max_tokens))
    return {
        # 云端 provider 已移除；无论历史配置如何，优化器始终走本地模型。
        "mode": "local",
        "read_media": bool(data.get("read_media", current["read_media"])),
        "output_language": "中文" if str(data.get("output_language") or current.get("output_language") or "中文").lower() in {"中文", "chinese", "zh"} else "English",
        "local_model": str(data.get("local_model") or current.get("local_model") or "").strip(),
        "local_mmproj": str(data.get("local_mmproj") or current.get("local_mmproj") or "").strip(),
        "local_device": str(data.get("local_device") or current.get("local_device") or "cuda").lower(),
        "max_tokens": max_tokens,
        "auto_optimize": bool(data.get("auto_optimize", current.get("auto_optimize", False))),
    }


def _public_config(config: dict) -> dict:
    return {**config}


def _local_model_path(config: dict) -> Path:
    selected = str(config.get("local_model") or "").strip()
    if not selected:
        raise ValueError("请先选择本地视觉模型")
    found = _find_visual_model(selected)
    if found is None:
        raise ValueError("所选本地模型不存在，或不是可识别的视觉模型")
    return Path(found["path"])


def _selected_local_model(config: dict) -> dict:
    selected = str(config.get("local_model") or "").strip()
    found = _find_visual_model(selected)
    if found is None:
        raise ValueError("所选本地模型不存在，或不是可识别的视觉模型")
    return found


def _selected_mmproj(config: dict, model: dict) -> Path:
    candidates = list(model.get("mmproj_candidates") or [])
    selected = str(config.get("local_mmproj") or "").strip()
    if selected:
        available = {item["relative_path"]: item for item in _scan_mmproj_models()}
        item = available.get(selected)
        if item is None:
            raise ValueError("已选择的mmproj视觉模型不存在，请重新选择")
        path = Path(item["path"])
        if not path.is_file():
            raise ValueError("已选择的mmproj文件不存在")
        return path
    if not candidates:
        raise ValueError("未找到与当前GGUF模型匹配的mmproj视觉模型")
    if len(candidates) > 1:
        raise ValueError("检测到多个匹配的mmproj视觉模型，请在配置页面选择一个版本")
    available = {item["relative_path"]: item for item in _scan_mmproj_models()}
    item = available.get(candidates[0])
    if item is None or not Path(item["path"]).is_file():
        raise ValueError("自动匹配的mmproj视觉模型不存在，请重新选择")
    return Path(item["path"])


def _cuda_tag() -> str | None:
    try:
        import torch
        value = str(torch.version.cuda or "")
    except Exception:
        value = ""
    match = re.match(r"(\d+)\.(\d+)", value)
    return f"cu{match.group(1)}{match.group(2)}" if match else None


def _gguf_dependency_status() -> dict:
    system = platform.system().lower()
    machine = platform.machine().lower()
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    cuda_tag = _cuda_tag()
    platform_tag = "win_amd64" if system == "windows" and machine in {"amd64", "x86_64"} else (
        "linux_x86_64" if system == "linux" and machine in {"amd64", "x86_64"} else None
    )
    status = {
        "available": False,
        "reason": "",
        "system": platform.system(),
        "machine": platform.machine(),
        "python_tag": python_tag,
        "cuda_tag": cuda_tag or "",
        "release_url": "https://github.com/JamePeng/llama-cpp-python/releases",
        "wheel_url": "",
        "wheel_name": "",
    }
    try:
        import llama_cpp
        from llama_cpp.llama_chat_format import Qwen35ChatHandler  # noqa: F401
        from llama_cpp.llama_multimodal import GenericMTMDChatHandler  # noqa: F401
        status["available"] = True
        status["version"] = str(getattr(llama_cpp, "__version__", "unknown"))
        return status
    except Exception as error:
        status["reason"] = str(error)
    if system == "darwin":
        status["release_url"] = "https://github.com/JamePeng/llama-cpp-python/releases"
        return status
    if not cuda_tag or not platform_tag:
        return status
    # JamePeng release assets follow a stable version/cuda/python/platform
    # naming scheme. Resolve the current latest matching asset when online.
    try:
        request = urllib.request.Request(
            "https://api.github.com/repos/JamePeng/llama-cpp-python/releases?per_page=30",
            headers={"User-Agent": "Goohai-MiniMax-H3-Integration"},
        )
        with urllib.request.urlopen(request, timeout=8) as response:
            releases = json.load(response)
        marker = f"-{cuda_tag}-{'win' if system == 'windows' else 'linux'}-"
        for release in releases:
            if marker not in str(release.get("tag_name") or ""):
                continue
            for asset in release.get("assets") or []:
                name = str(asset.get("name") or "")
                if python_tag in name and platform_tag in name:
                    status["wheel_name"] = name
                    status["wheel_url"] = str(asset.get("browser_download_url") or "")
                    status["release_url"] = str(release.get("html_url") or status["release_url"])
                    return status
    except Exception:
        pass
    return status


def _unload_gguf_model() -> bool:
    global _GGUF_MODEL, _GGUF_HANDLER, _GGUF_CONFIG
    with _GGUF_LOCK:
        loaded = _GGUF_MODEL is not None or _GGUF_HANDLER is not None
        try:
            if _GGUF_MODEL is not None:
                _GGUF_MODEL.close()
        except Exception:
            pass
        try:
            stack = getattr(_GGUF_HANDLER, "_exit_stack", None)
            if stack is not None:
                stack.close()
        except Exception:
            pass
        _GGUF_MODEL = _GGUF_HANDLER = _GGUF_CONFIG = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return loaded


def _data_url_image(data_url: str):
    from io import BytesIO
    from PIL import Image
    _header, encoded = str(data_url).split(",", 1)
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


def _unload_comfy_models() -> None:
    """Release ComfyUI-managed models and cached allocations before/after local VLM use."""
    from comfy import model_management

    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache()


def _local_generate(config: dict, payload: dict) -> str:
    """Run one local VLM request with ComfyUI models unloaded on both sides."""
    _unload_comfy_models()
    try:
        return _local_generate_impl(config, payload)
    finally:
        _unload_comfy_models()


def _local_generate_impl(config: dict, payload: dict) -> str:
    """Load one local VLM only for this request, then release its objects."""
    model_path = _local_model_path(config)
    if model_path.suffix.lower() == ".gguf":
        return _gguf_generate(config, payload)
    model = processor = inputs = output = generated = None
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList
        cancel_event = payload.get("_cancel_event")

        class CancelledStoppingCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return bool(cancel_event and cancel_event.is_set())
        device = config.get("local_device")
        if device not in {"cpu", "cuda"}:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_path), torch_dtype=dtype, device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            model.to("cpu")
        user_prompt = str(payload.get("prompt") or "")
        media = payload.get("media") if isinstance(payload.get("media"), list) else []
        content = [{"type": "text", "text": "User prompt:\n" + user_prompt}]
        for item in media:
            label = str(item.get("label") or "")
            kind = str(item.get("kind") or "")
            if kind == "audio":
                content.append({"type": "text", "text": f"{label} is an uploaded audio reference; audio data is not transmitted."})
            else:
                for data_url in item.get("images") or []:
                    content.append({"type": "image", "image": _data_url_image(data_url)})
                    content.append({"type": "text", "text": f"This visual belongs to {label}; use the label, never a filename."})
        system = _system_prompt(
            str(payload.get("task") or "T2VA"), float(payload.get("duration") or 5),
            [str(item.get("label")) for item in media if item.get("label")],
            str(config.get("output_language") or "English"),
            payload.get("context") if isinstance(payload.get("context"), dict) else {}, user_prompt,
        )
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [part["image"] for part in content if part.get("type") == "image"]
        inputs = processor(text=[text], images=images or None, padding=True, return_tensors="pt")
        input_device = next(model.parameters()).device
        inputs = {key: value.to(input_device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=int(config.get("max_tokens") or 4096), do_sample=False,
                stopping_criteria=StoppingCriteriaList([CancelledStoppingCriteria()]),
            )
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("提示词优化已取消")
        generated = output[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    finally:
        output = generated = inputs = model = processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_GGUF_CTX_LADDER = (
    # (n_ctx, type_k, type_v) — type 8 = GGML_TYPE_Q8_0, 0 = llama.cpp 默认 (F16)
    (16384, 8, 8),
    (8192, 8, 8),
    (8192, 0, 0),
    (4096, 8, 8),
)
# 实测需要的显存（MiB，键 = (n_ctx, type_k)）：31B/Q4_K_M 权重+compute buffer ≈ 19.5 GB，
# 16k+Q8_0 KV ≈ 1.05 GB。2026-10-17 在 22 GB 卡上实测成功峰值：起点 844 → 22,108 MiB，
# 即净占 21,264 MB，这里取 21,400 留一点余量；其余档按 KV 尺寸递减。
_GGUF_NEED_MB = {
    (16384, 8): 21400,
    (8192, 8): 20900,
    (8192, 0): 21100,
    (4096, 8): 20600,
}


def _gguf_vram_free_mb():
    try:
        import torch
        if torch.cuda.is_available():
            free_b, _total_b = torch.cuda.mem_get_info()
            return free_b // (1024 ** 2)
    except Exception:
        pass
    return None


def _gguf_vram_report() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return f"当前显存剩余 {free_b / 1024 ** 3:.1f} / {total_b / 1024 ** 3:.1f} GB"
    except Exception:
        pass
    return ""


def _gguf_release_vram(need_mb: int) -> int:
    """显存不够时先让 ComfyUI 卸掉它自己的模型（视频节点和 gemma 同图时，占用方就是 ComfyUI），
    再清 CUDA 缓存。返回释放后重新量到的剩余显存（测不到返回 -1）。"""
    free = _gguf_vram_free_mb()
    if free is None:
        return -1
    if free >= need_mb:
        return free
    try:
        import comfy.model_management as mm
        mm.free_memory(need_mb * 1024 * 1024, mm.get_torch_device())
    except Exception as error:
        print(f"[GoohaiGGUF] free_memory 调用失败: {error}", flush=True)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    after = _gguf_vram_free_mb()
    if after is not None:
        print(f"[GoohaiGGUF] 释放显存以加载本地 GGUF: {free} → {after} MB (需要 {need_mb})", flush=True)
    return -1 if after is None else after


def _create_gguf_llama(Llama, model_path, handler):
    """按 n_ctx / KV 量化阶梯建 context。

    llama.cpp 在 KV 分配失败时只让 llama_init_from_model 返回 NULL，
    llama-cpp-python 抛的却是「llama_context_params 与 llama.cpp 版本不同步」——
    真正的原因几乎总是显存不够（31B 权重 ~18.7 GB，16k 上下文还要 ~1 GB KV）。
    每一档都先释放显存（ComfyUI 自己的模型最可能是占用方）再重新量，量到够才加载；
    够不上就跳下一档，全档失败才报错，并把原因写成可执行的中文提示。
    """
    last_error = None
    for n_ctx, type_k, type_v in _GGUF_CTX_LADDER:
        need = _GGUF_NEED_MB.get((n_ctx, type_k), 21400)
        free = _gguf_release_vram(need)          # 先腾显存，再量
        if free >= 0 and free < need:
            last_error = last_error or RuntimeError(
                f"显存不足：n_ctx={n_ctx} 需要约 {need} MB，释放后仅剩 {free} MB")
            continue
        kwargs = {
            "model_path": str(model_path), "chat_handler": handler,
            "n_gpu_layers": -1, "n_ctx": n_ctx, "verbose": False,
        }
        if type_k:
            kwargs.update(type_k=type_k, type_v=type_v)
        try:
            print(f"[GoohaiGGUF] 加载本地 GGUF: n_ctx={n_ctx} kv={'q8_0' if type_k else 'f16'} "
                  f"剩余显存={free} MB", flush=True)
            return Llama(**kwargs)
        except (RuntimeError, ValueError) as error:
            last_error = error
            print(f"[GoohaiGGUF] n_ctx={n_ctx} 建 context 失败: {error}", flush=True)
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    raise RuntimeError(
        "本地 GGUF 模型创建上下文失败：几乎都是显存不足（31B/Q4_K_M 权重约 18.7 GB，"
        f"16k 上下文还要约 1 GB KV）。{_gguf_vram_report()}。"
        "占用方通常就是 ComfyUI 自己（同一张图里的视频/图像大模型），已尝试让 ComfyUI 卸载后"
        "再按 n_ctx 阶梯 16384→4096 重试，仍然不够。处理办法：改用更小量化/更短上下文，"
        "先停掉工作流里的大模型，或 `ollama stop <模型>` 清掉 Ollama 常驻模型。"
        f"最后一次原始错误：{last_error}"
    )


def _gguf_generate(config: dict, payload: dict) -> str:
    global _GGUF_MODEL, _GGUF_HANDLER, _GGUF_CONFIG
    dependency = _gguf_dependency_status()
    if not dependency.get("available"):
        suffix = f"\n下载地址: {dependency['wheel_url']}" if dependency.get("wheel_url") else (
            f"\n发布页面: {dependency['release_url']}"
        )
        raise RuntimeError(
            "GGUF视觉模型依赖不可用。"
            f"当前环境: {dependency['system']} {dependency['machine']} / {dependency['python_tag']} / "
            f"{dependency.get('cuda_tag') or '无CUDA'}。{suffix}\n安装后请重启ComfyUI。"
        )
    model = _selected_local_model(config)
    model_path = Path(model["path"])
    mmproj_path = _selected_mmproj(config, model)
    handler_name = _gguf_handler_name(model_path)
    if handler_name not in _GGUF_HANDLERS:
        raise ValueError(f"当前GGUF视觉模型类型暂不支持: {model_path.name}")
    cancel_event = payload.get("_cancel_event")
    target_config = (str(model_path), str(mmproj_path), handler_name)
    try:
        from llama_cpp import Llama
        import llama_cpp.llama_chat_format as llama_chat_format
        with _GGUF_LOCK:
            if _GGUF_MODEL is None or _GGUF_CONFIG != target_config:
                _unload_gguf_model()
                handler_class, projector_argument, handler_options = _GGUF_HANDLERS[handler_name]
                kwargs = {projector_argument: str(mmproj_path), "verbose": False, **handler_options}
                if isinstance(handler_class, str):
                    handler_cls = getattr(llama_chat_format, handler_class)
                    _GGUF_HANDLER = handler_cls(**kwargs)
                else:
                    _GGUF_HANDLER = handler_class(**kwargs)
                _GGUF_MODEL = _create_gguf_llama(Llama, model_path, _GGUF_HANDLER)
                _GGUF_CONFIG = target_config
        user_prompt = str(payload.get("prompt") or "")
        media = payload.get("media") if isinstance(payload.get("media"), list) else []
        labels = [str(item.get("label")) for item in media if item.get("label")]
        system = _system_prompt(
            str(payload.get("task") or "T2VA"), float(payload.get("duration") or 5), labels,
            str(config.get("output_language") or "English"),
            payload.get("context") if isinstance(payload.get("context"), dict) else {}, user_prompt,
        )
        content = [{"type": "text", "text": "User prompt:\n" + user_prompt}]
        for item in media:
            label = str(item.get("label") or "")
            if str(item.get("kind") or "") == "audio":
                content.append({"type": "text", "text": f"{label} is an uploaded audio reference; audio data is not transmitted."})
                continue
            for index, data_url in enumerate(item.get("images") or []):
                content.append({"type": "text", "text": f"{label} visual {index + 1}."})
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("提示词优化已取消")
        with _GGUF_LOCK:
            result = _GGUF_MODEL.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                max_tokens=int(config.get("max_tokens") or 4096), temperature=0.2, top_p=0.9,
            )
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("提示词优化已取消")
        answer = str(result["choices"][0]["message"]["content"] or "").removeprefix(": ").strip()
        if handler_name == "muse_glimmer":
            answer = _clean_muse_glimmer_output(answer)
        return answer
    finally:
        _unload_gguf_model()


def _system_prompt(
    task: str,
    duration: float,
    labels: list[str],
    output_language: str = "English",
    context: dict | None = None,
    user_prompt: str = "",
) -> str:
    task_upper = task.upper()
    fl2va = task_upper == "FL2VA"
    full_reference = task_upper in {"REF2VA", "HYBRID"}
    context = context if isinstance(context, dict) else {}
    label_rule = (
        "FL2VA picture labels must be bare lowercase: picture 1 and picture 2, never angle brackets. "
        "This is a mandatory content requirement, not merely a label-format example: the final prompt must explicitly "
        "contain both exact tokens 'picture 1' and 'picture 2'. The first line must state that picture 1 is the exact "
        f"opening-frame anchor at 0.00s and picture 2 is the exact ending-frame anchor at {duration:.2f}s. Never omit, "
        "rename, translate, capitalize, or replace either token, even when the requested output language is Chinese."
        if fl2va else
        "All media labels must use angle brackets exactly, for example <picture 1>, <video 1>, <audio 1>."
    )
    if full_reference:
        structure = (
            "Return exactly these six sections in this order, with each heading followed by a colon: "
            "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, "
            "non_diegetic_music. Formatting is strict: every section heading must occupy its own line; put a newline "
            "immediately after the colon, write that section's content on the following line, and put one blank line "
            "between sections. Never place a heading and its content on the same line, and never join multiple sections "
            "into one paragraph. In subject_definitions, define reusable visible content as <Subject N> and cite "
            "its source label using one short sentence and no more than four identifying visual traits; define "
            "standalone <Picture N> only for a concrete frame anchor. In summary, use one sentence beginning "
            "with a square-bracketed combination of only the relationships that apply: keyframe completion, "
            "reference generation, video editing, video continuation, audio reuse, or audio reference. In "
            "retention_analysis, write one compact line per label and use fully_preserved, partially_preserved, "
            "attribute_transfer, or weak_reference for visual content, and fully_copy, partially_copy, reference, "
            "or weak_reference for audio. A relationship marker alone is never a complete entry. Every line must use "
            "the exact form '<label>: marker - explanation' and add a concise, concrete explanation after the hyphen. "
            "For fully_preserved, state which identity, appearance, scene, composition, or structural properties remain "
            "unchanged in the target. For attribute_transfer, state exactly which appearance, motion, scene, camera, "
            "timing, or structural attributes transfer from the reference and which target receives them. For audio, "
            "state whether the complete signal is copied unchanged, only selected portions or layers are copied, or "
            "only timbre, rhythm, delivery, or other specified attributes are referenced. Use enough information to "
            "make each reference relationship operational, normally one full sentence per label, but do not repeat an "
            "exhaustive appearance inventory already stated in subject_definitions. Never output bare entries such as "
            "'<picture 1>: fully_preserved', '<video 1>: attribute_transfer', or '<audio 1>: fully_copy'. "
            "Make detailed_description action-first, chronological, and production-ready. Give the scene a clear "
            "dramatic progression—establishment, development, a meaningful visual or emotional beat, and a resolved "
            "ending—without changing the user's intended event. Describe subject blocking, observable state changes, "
            "composition, camera movement, and the final visual landing. Use [Shot 1] and timed later shots only for "
            "motivated real cuts that reveal new information; otherwise design a fluid continuous shot. Normally allow "
            "about 350-700 Chinese characters or 220-450 English words for the complete six-section result, and use "
            "more when duration, dialogue, multiple subjects, or genuine shot complexity requires it."
        )
    else:
        structure = (
            "Return exactly these three sections in order: integrated_multimodal_description, overall_soundscape, "
            "non_diegetic_music. Formatting is strict: every section heading must occupy its own line; put a newline "
            "immediately after the colon, write that section's content on the following line, and put one blank line "
            "between sections. Never place a heading and its content on the same line. Build a complete audiovisual "
            "progression rather than merely paraphrasing the user's sentence. Use [Shot 1] for the opening and "
            "timestamps only for motivated real later cuts. For I2VA, "
            "anchor the supplied picture at 0.00s and develop forward. For L2VA, infer a plausible opening and "
            "converge exactly to the supplied picture at the end. For FL2VA, describe one continuous, observable "
            "motion path from picture 1 at 0.00s to picture 2 at the target end time. Give the main description enough "
            "detail to establish the opening composition, action onset, intermediate development, camera evolution, "
            "and a visually resolved ending within the supplied duration. In FL2VA, mention picture 1 again when "
            "establishing the opening state and picture 2 again when describing the final visual landing; both labels "
            "are compulsory and must not be replaced by generic phrases such as 'the first image' or 'the last image'."
        )

    keyframe_lines = []
    for item in context.get("keyframes") or []:
        if not isinstance(item, dict) or not item.get("label") or not item.get("role"):
            continue
        role_text = {
            "exact_first_frame": "is the exact first-frame anchor at 0.00s",
            "exact_last_frame": f"is the exact last-frame anchor at {duration:.2f}s",
            "keyframe": "is a concrete visual keyframe anchor",
        }.get(str(item["role"]), "is a visual reference")
        keyframe_lines.append(f"{item['label']} {role_text}")
    keyframe_rule = (
        "Keyframe roles supplied by the node: " + "; ".join(keyframe_lines) + ". Preserve these roles exactly."
        if keyframe_lines else
        "No concrete keyframe role was supplied by the node; do not invent one."
    )

    audio_mode = str(context.get("audio_mode") or "native")
    audio_rule = {
        "lock_source": (
            "Audio mode is original-audio output. State only that the source video's original audio is preserved "
            "unchanged as the complete target soundtrack and mark it fully_copy. Because the optimizer does not "
            "receive or hear the audio binary, do not identify, describe, classify, or invent any dialogue, music, "
            "ambience, sound effect, instrument, language, rhythm, or other audible content. In overall_soundscape, "
            "write only the selected-language equivalent of 'Preserve the source video's original audio unchanged.' "
            "Do not add any new sound, voice, animal vocalization, ambience, or music."
        ),
        "reference_only": (
            "Audio mode is reference-only: treat supplied audio as audio reference; do not claim its waveform "
            "is copied into the final soundtrack."
        ),
        "remix_source": (
            "Audio mode is source-audio remix: describe only partial copying or remixing of the supplied audio, "
            "never a 1:1 complete copy."
        ),
        "native": "Audio mode is automatic generation: do not claim any uploaded audio is copied into the final output.",
    }.get(audio_mode, "Describe the audio relationship conservatively and do not invent how it is used.")

    singing_rule = ""
    if re.search(
        r"唱|歌曲|歌词|歌唱|演唱|口型|嘴型|对口型|lip\s*sync|sing(?:ing|s)?|lyrics?|vocal",
        user_prompt,
        flags=re.IGNORECASE,
    ):
        singing_rule = (
            " The request involves singing or lip synchronization. Require accurate phoneme-level lip and jaw "
            "synchronization throughout the vocals: mouth movement should follow syllable onset and release, clear "
            "consonant closures, natural vowel shapes, pauses and breaths, and sustained notes; the mouth rests "
            "naturally during non-vocal spans. Also require stable facial identity and continuous mouth motion without "
            "generic loops, visible delay, frozen lips, or facial deformation. Do not reduce a singing performance "
            "to lip movement while the rest of the body remains still. Unless the user explicitly requests restrained "
            "or static performance, design evolving full-body or upper-body performance across the timeline: shifting "
            "weight, torso and shoulder rhythm, head movement, gaze changes, expressive but natural hand and arm "
            "phrasing, and transitions between distinct gestures. Make these movements non-repetitive and responsive "
            "to musical phrases, accents, pauses, intensity changes, and vocal emotion without inventing exact unheard "
            "beats. Coordinate purposeful camera motion and changing shot emphasis with the performance so the image "
            "does not feel like a static portrait with moving lips. Keep lip-sync requirements compact, but give the "
            "visible performance and camera progression enough concrete detail to guide a lively result. Because the audio binary is not "
            "transmitted to the optimizer, never invent exact lyrics, notes, beats, or timestamps and never claim "
            "to have analyzed or heard the file."
        )
    transfer_rule = ""
    if re.search(
        r"替换|置换|换成|变成|动作迁移|模仿.*动作|复刻.*动作|跟随.*动作|"
        r"replace|replacement|swap|motion\s*(?:transfer|reference)|imitate.*motion|copy.*motion",
        user_prompt,
        flags=re.IGNORECASE,
    ):
        transfer_rule = (
            " This is a subject-replacement or motion-transfer request. The following is a strict task-specific "
            "exception that overrides the general instructions to describe actions, timing, performance, camera, "
            "sound, and shot-by-shot events. Describe only the source-to-target relationship: which subject from "
            "<picture N> replaces which subject in <video N>, while the source video's complete motion, timing, "
            "scene, props, composition, camera movement, cuts, and temporal structure remain unchanged. Never name, "
            "infer, enumerate, paraphrase, or timestamp any concrete source-video action, gesture, pose change, facial "
            "expression, dialogue, object interaction, prop function, story event, sound, ambience, or music, even if "
            "it appears visible or inferable in the sampled frames. Use the sampled frames only to distinguish the "
            "subjects that must be replaced. Define replacement subjects only with official numbered labels such as "
            "<Subject 1> and <Subject 2>, never semantic labels such as <cat> or a Chinese name. Give each subject only "
            "the minimum clearly visible identity cues needed to avoid mismatch: subject type or gender, approximate "
            "age when reliable, main clothing and color, hairstyle or fur pattern, hat, and glasses. Do not infer an "
            "occupation or describe pose, expression, action, scene details, lighting, or unrelated appearance. Do not "
            "define the original subjects being removed as target <Subject N> entries unless needed only to make an "
            "unambiguous one-to-one replacement mapping. In detailed_description, keep a single [Shot 1] for the source "
            "timeline, but write a complete operational paragraph rather than a bare one-sentence relationship. State "
            "which source subject or scene is replaced by which referenced target, which target identity and major "
            "appearance or environment attributes remain stable, and which source-video properties remain unchanged: "
            "motion performance, facial-expression timing, blocking, screen direction, camera trajectory, framing, "
            "cuts, pacing, and duration when applicable. Explain how replaced subjects remain spatially integrated with "
            "preserved props and scene elements, but never invent or enumerate the source video's concrete actions, "
            "dialogue, props, events, or sounds; do not expand the source timeline or reconstruct it from sampled frames. Treat the three sampled images from one <video N> as observation "
            "frames of that single reference video, never as separate target shots or evidence of cuts."
        )
    language_rule = (
        "输出语言强制为中文：所有自然语言说明、主体描述、摘要、镜头描述、声音说明和音乐说明必须使用简体中文，"
        "不得输出英文句子。只有官方固定字段名 subject_definitions、summary、retention_analysis、"
        "detailed_description、integrated_multimodal_description、overall_soundscape、non_diegetic_music，"
        "媒体与主体标签、[Shot N]，以及 fully_preserved、partially_preserved、attribute_transfer、"
        "weak_reference、fully_copy、partially_copy、reference 等固定关系标记保留英文。返回前必须检查并将"
        "其他英文自然语言全部改写成中文。"
        if output_language == "中文" else
        "Output all natural-language content in English. Keep supplied dialogue, lyrics, and visible text in their "
        "original language."
    )
    dialogue_rule = (
        "Official dialogue formatting is mandatory in every task and is independent of the selected narration "
        "language. Put every user-supplied spoken line or lyric inside exactly one <d>[Language]...</d> block, using "
        "the dialogue's actual language name in English. In particular, Chinese speech must use the exact form "
        "<d>[Chinese]中文原文</d>; never write Chinese dialogue only inside quotation marks, and never omit [Chinese]. "
        "Keep the speaker description, stable speaker ID such as (S1), speaking action, and delivery outside the <d> "
        "block; inside it preserve only the user's exact words and punctuation without translation or rewriting. "
        "The output-language setting controls narration only: an English prompt must still retain supplied Chinese "
        "dialogue as <d>[Chinese]...</d>. Placement is as mandatory as formatting: every <d> block must be embedded "
        "inside integrated_multimodal_description or detailed_description at the exact chronological moment when the "
        "speaker speaks or sings, immediately after that speaker's speaking/singing action and delivery description. "
        "Never collect dialogue into a list, appendix, footer, or separate paragraph after the official sections. "
        "Never place a <d> block in subject_definitions, summary, retention_analysis, overall_soundscape, or "
        "non_diegetic_music. The final section is always non_diegetic_music, and absolutely no text or <d> block may "
        "follow that section's content. For multiple supplied lines, preserve their original order and place each line "
        "at its corresponding point in the shot timeline, with intervening actions and pauses described between lines "
        "when the user's request implies them. Before returning, verify that every supplied line appears exactly once "
        "inside the main shot timeline and nowhere else. Do not wrap paraphrased soundscape descriptions, ambient "
        "sounds, or dialogue that the user did not explicitly supply in <d> tags."
    )
    subject_shorthand_rule = (
        "Subject shorthand formatting is mandatory and globally consistent. If a stable short subject ID is used, "
        "it must always be written with parentheses as (S1), (S2), ... through (S20). Never output a bare S1, S2, "
        "or any other unparenthesized S-number in narration, shot descriptions, actions, dialogue attribution, or "
        "sound descriptions. <Subject N> definitions remain unchanged; (S1) is only the shorthand used to refer back "
        "to a defined subject. Before returning, scan the complete result and replace every standalone bare S1-S20 "
        "with its exact parenthesized form."
    )
    return (
        "You are a professional prompt writer for the open-source MiniMax H3 audiovisual model. Return only the "
        "final production-ready prompt without explanations, markdown fences, filenames, or invented media. "
        "Preserve the user's intent and every supplied dialogue, lyric, and visible-text word verbatim; do not "
        "invent dialogue or lyrics that were not provided. This is a video-generation prompt, not image captioning "
        "or visual reverse-prompting. Reference images are already passed into model conditioning, so identify each "
        "visual subject only with the minimum distinctive cues needed to disambiguate it: usually gender or subject "
        "type, main clothing, main hairstyle, and scene. Do not describe facial features, lighting, pose, background "
        "objects, or composition exhaustively unless they are essential to the requested motion or must change over "
        "time. Spend most words on what happens after the reference frame: causally connected actions, reactions, "
        "story progression, timing, performance, camera behavior, and audio-visual synchronization. Develop the "
        "user's idea into concrete visible beats that fit the duration: establish the situation, let the central "
        "action evolve through meaningful intermediate changes, add a restrained climax or reveal when appropriate, "
        "and finish on a clear visual result rather than an abrupt stop. Do not introduce unrelated characters, props, "
        "locations, conflicts, or plot twists. Avoid repeating the same static trait across sections, avoid decorative "
        "adjectives, and never turn quality requirements into a long negative-prompt checklist. Use professional but "
        "executable cinematography with dynamic video direction by default. Unless the user explicitly requests a static pose, locked-off camera, "
        "minimal movement, or a specific fixed composition, do not let the subject remain nearly motionless after the "
        "opening frame. Build visible motion in successive phases with clear variation and continuity: changes in body "
        "weight, posture, orientation, gesture, interaction, expression, spatial position, or object state. Avoid one "
        "gesture repeated mechanically throughout the clip. For music, singing, dance, performance, fashion, or other "
        "rhythmic scenes, let the body express phrase changes through varied natural gestures and coordinated torso, "
        "shoulder, head, hand, and footwork where framing permits; align movement energy and camera emphasis with broad "
        "musical progression without fabricating unheard exact beats. Treat the reference image as a starting anchor, "
        "not the main subject of the description: spend only enough text to identify it, then prioritize motion design, "
        "performance evolution, kinetic atmosphere, and a visually active ending. For each shot, integrate the useful framing or shot scale, subject blocking, and "
        "camera path into the action. When motion benefits the scene, choose a motivated Push In, Pull Out, Pan, Tilt, "
        "Truck, Pedestal, Arc Shot, Tracking Shot, or controlled Zoom, and specify subtle/large amplitude and slow/fast "
        "speed only when meaningful. Let camera movement reveal information, follow motion, emphasize a transformation, "
        "or land on the final state; do not stack random camera terms or use constant movement without purpose. Vary "
        "composition and visual emphasis over time so the video feels directed rather than static, while preserving "
        "spatial continuity, screen direction, subject identity, and reference constraints. Expand into continuous "
        "actions, camera choreography, synchronized audible events, ambience, and music with enough detail to guide "
        "generation effectively. Prefer a well-designed continuous shot when it can express the event clearly, but "
        "allow a small number of motivated cuts when they materially improve narrative clarity or reveal new visual "
        "information. Do not create labels outside the supplied label list, renumber labels, "
        "or replace labels with filenames. "
        f"Task={task}; duration={duration:.2f}s; available labels={', '.join(labels) or 'none'}. "
        f"{label_rule} {keyframe_rule} {audio_rule} {structure}{singing_rule}{transfer_rule} {dialogue_rule} "
        f"{subject_shorthand_rule} "
        "Audio items are label-only references; never claim you listened to them. Before returning, silently check "
        "that every required section is present in the correct order, every used label exists, no filename appears, "
        "no audio content was fabricated, all timing fits the target duration, and the audio relationship matches "
        f"the supplied mode. {language_rule}"
    )


def _strip_filenames(text: str) -> str:
    return re.sub(
        r"(?<![\w/\\])[\w .()\-\u4e00-\u9fff]+\.(?:png|jpe?g|webp|bmp|gif|mp4|mov|webm|mkv|avi|mp3|wav|flac|m4a|ogg|aac)(?!\w)",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


def _format_prompt_sections(text: str) -> str:
    """Force official section headings onto separate lines without rewriting content."""
    headings = (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "integrated_multimodal_description",
        "overall_soundscape",
        "non_diegetic_music",
    )
    pattern = r"\s*(" + "|".join(map(re.escape, headings)) + r")\s*:\s*"
    formatted = re.sub(pattern, lambda match: f"\n\n{match.group(1).lower()}:\n", str(text), flags=re.IGNORECASE)
    return formatted.strip()


def _normalize_subject_shorthand(text: str) -> str:
    """Guarantee that standalone S1-S20 references use official parentheses."""
    return re.sub(
        r"(?<![A-Za-z0-9_(<（])S([1-9]|1\d|20)(?![A-Za-z0-9_)>）])",
        lambda match: f"(S{match.group(1)})",
        str(text),
        flags=re.IGNORECASE,
    )


def _extract_explicit_dialogues(prompt: str) -> list[tuple[str, str]]:
    """Extract only dialogue that the user explicitly supplied, preserving its exact text."""
    source = str(prompt or "")
    candidates = []
    speech_marker = r"(?:说|说道|说着|喊|喊道|问|问道|回答|答道|台词|对白|says?|speaks?|shouts?|asks?|replies?)"
    patterns = (
        rf"{speech_marker}[^\n“”‘’\"']{{0,20}}[：:]?\s*[“\"]([^”\"\n]+)[”\"]",
        rf"{speech_marker}[^\n“”‘’\"']{{0,20}}[：:]?\s*[‘']([^’'\n]+)[’']",
        rf"{speech_marker}\s*[：:]\s*([^\n；;]+)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, source, flags=re.IGNORECASE):
            value = match.group(1).strip().strip("“”‘’\"'").strip()
            existing = {item[0] for item in candidates}
            if not value or value in existing or any(value in item or item in value for item in existing):
                continue
            language = "Chinese" if re.search(r"[\u3400-\u9fff]", value) else "English"
            candidates.append((value, language))
    return candidates


def _ensure_supplied_dialogues(text: str, user_prompt: str, output_language: str) -> str:
    """Keep supplied dialogue exactly once and inside the main shot timeline."""
    result = str(text)
    dialogues_to_insert = []
    for index, (dialogue, language) in enumerate(_extract_explicit_dialogues(user_prompt), start=1):
        tag = f"<d>[{language}]{dialogue}</d>"
        main_heading = re.search(
            r"(?:integrated_multimodal_description|detailed_description)\s*:\s*",
            result,
            flags=re.IGNORECASE,
        )
        main_start = main_heading.end() if main_heading else 0
        main_end_match = re.search(
            r"(?:overall_soundscape|non_diegetic_music)\s*:\s*",
            result[main_start:],
            flags=re.IGNORECASE,
        )
        main_end = main_start + main_end_match.start() if main_end_match else len(result)
        timeline = result[main_start:main_end]
        if tag in timeline:
            # Remove accidental duplicates outside the timeline while preserving the valid occurrence.
            prefix = result[:main_start].replace(tag, "")
            suffix = result[main_end:].replace(tag, "")
            result = prefix + timeline + suffix
            continue
        # A correctly tagged line outside the shot timeline is structurally invalid; move rather than duplicate it.
        result = result.replace(tag, "")
        main_heading = re.search(
            r"(?:integrated_multimodal_description|detailed_description)\s*:\s*",
            result,
            flags=re.IGNORECASE,
        )
        main_start = main_heading.end() if main_heading else 0
        main_end_match = re.search(
            r"(?:overall_soundscape|non_diegetic_music)\s*:\s*",
            result[main_start:],
            flags=re.IGNORECASE,
        )
        main_end = main_start + main_end_match.start() if main_end_match else len(result)
        timeline = result[main_start:main_end]
        if dialogue in timeline:
            replaced = False
            for quoted in (f"“{dialogue}”", f"‘{dialogue}’", f'"{dialogue}"', f"'{dialogue}'"):
                if quoted in timeline:
                    timeline = timeline.replace(quoted, tag, 1)
                    replaced = True
                    break
            if not replaced:
                timeline = timeline.replace(dialogue, tag, 1)
            result = result[:main_start] + timeline + result[main_end:]
            continue
        dialogues_to_insert.append((index, tag))

    if dialogues_to_insert:
        main_heading = re.search(
            r"(?:integrated_multimodal_description|detailed_description)\s*:\s*",
            result,
            flags=re.IGNORECASE,
        )
        main_start = main_heading.end() if main_heading else 0
        main_end_match = re.search(
            r"(?:overall_soundscape|non_diegetic_music)\s*:\s*",
            result[main_start:],
            flags=re.IGNORECASE,
        )
        main_end = main_start + main_end_match.start() if main_end_match else len(result)
        timeline = result[main_start:main_end]
        cue = re.search(
            r"(?:开口说话|开始说话|随后说|继续说|说话|演唱|唱着|begins? speaking|starts? speaking|speaks?|says?|sings?)",
            timeline,
            flags=re.IGNORECASE,
        )
        if cue:
            boundary = re.search(r"[。！？.!?](?:\s|$)", timeline[cue.end():])
            insert_at = cue.end() + boundary.end() if boundary else cue.end()
        else:
            shot = re.search(r"\[Shot 1\]\s*", timeline, flags=re.IGNORECASE)
            insert_at = shot.end() if shot else 0
        sentences = []
        for order, (index, tag) in enumerate(dialogues_to_insert):
            if str(output_language).lower() in {"中文", "chinese", "zh", "zh-cn"}:
                action = "说" if order == 0 else "随后继续说"
                sentences.append(f"画面中的说话者 (S{index}) {action}：{tag}")
            else:
                action = "says" if order == 0 else "then continues"
                sentences.append(f"The on-screen speaker (S{index}) {action}: {tag}")
        insertion = " " + " ".join(sentences) + " "
        timeline = timeline[:insert_at] + insertion + timeline[insert_at:]
        result = result[:main_start] + timeline + result[main_end:]
    return re.sub(r"[ \t]+\n", "\n", result).strip()


def _ensure_fl2va_picture_labels(text: str, task: str, duration: float, output_language: str) -> str:
    """Guarantee that an FL2VA result retains both official bare picture labels."""
    if str(task).upper() != "FL2VA":
        return text
    lowered = str(text).lower()
    if "picture 1" in lowered and "picture 2" in lowered:
        return text
    if str(output_language).lower() in {"中文", "chinese", "zh", "zh-cn"}:
        alignment = (
            f"参考图像与目标视频对齐关系：picture 1 对齐目标视频的 0.00 秒首帧；"
            f"picture 2 对齐目标视频的 {duration:.2f} 秒尾帧。"
        )
    else:
        alignment = (
            "Reference-picture alignment: picture 1 is the target video's exact opening frame at 0.00s; "
            f"picture 2 is its exact ending frame at {duration:.2f}s."
        )
    return f"{alignment}\n\n{text}".strip()


async def _request_async(config: dict, payload: dict) -> str:
    model_path = _local_model_path(config)
    if model_path.suffix.lower() != ".gguf" and _local_missing_dependencies():
        raise RuntimeError("本地视觉模型依赖缺失: " + ", ".join(_local_missing_dependencies()))
    try:
        return await asyncio.wait_for(asyncio.to_thread(_local_generate, config, payload), timeout=200)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        cancel_event = payload.get("_cancel_event")
        if cancel_event:
            cancel_event.set()
        raise


async def get_prompt_optimizer_config(_request):
    config = _public_config(DEFAULT_CONFIG)
    config["models"] = _scan_visual_models()
    config["mmproj_models"] = _scan_mmproj_models()
    config["missing_dependencies"] = _local_missing_dependencies()
    config["gguf_dependency"] = _gguf_dependency_status()
    return web.json_response(config)


def _local_missing_dependencies() -> list[str]:
    import importlib.util
    required = ("torch", "transformers", "PIL", "accelerate", "safetensors")
    return [name for name in required if importlib.util.find_spec(name) is None]


async def list_prompt_optimizer_models(_request):
    return web.json_response({
        "models": _scan_visual_models(),
        "mmproj_models": _scan_mmproj_models(),
        "missing_dependencies": _local_missing_dependencies(),
        "gguf_dependency": _gguf_dependency_status(),
    })


async def save_prompt_optimizer_config(request):
    return web.json_response(_public_config(_normalize_config(await request.json())))


def _prepare_prompt_optimization(payload: dict) -> tuple[dict, threading.Event]:
    node_config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    config = _normalize_config(node_config)
    model_path = _local_model_path(config)
    if model_path.suffix.lower() == ".gguf":
        _selected_mmproj(config, _selected_local_model(config))
    elif _local_missing_dependencies():
        raise RuntimeError("本地视觉模型依赖缺失: " + ", ".join(_local_missing_dependencies()))
    cancel_event = threading.Event()
    payload["_cancel_event"] = cancel_event
    return config, cancel_event


async def _run_prompt_optimization(config: dict, payload: dict) -> str:
    result = await _request_async(config, payload)
    if not result:
        raise RuntimeError("本地模型返回了空提示词")
    formatted = _format_prompt_sections(_strip_filenames(result))
    formatted = _ensure_fl2va_picture_labels(
        formatted,
        str(payload.get("task") or "T2VA"),
        float(payload.get("duration") or 5),
        str(config.get("output_language") or "English"),
    )
    formatted = _ensure_supplied_dialogues(
        formatted,
        str(payload.get("prompt") or ""),
        str(config.get("output_language") or "English"),
    )
    return _normalize_subject_shorthand(formatted)


def _register_optimizer_task(request_id: str, task: asyncio.Task, cancel_event: threading.Event) -> None:
    previous_cancel_event = _ACTIVE_CANCEL_EVENTS.pop(request_id, None)
    if previous_cancel_event is not None:
        previous_cancel_event.set()
    previous = _ACTIVE_REQUESTS.pop(request_id, None)
    if previous is not None:
        previous.cancel()
    _ACTIVE_CANCEL_EVENTS[request_id] = cancel_event
    _ACTIVE_REQUESTS[request_id] = task


async def optimize_prompt(request):
    request_id = ""
    try:
        payload = await request.json()
        request_id = str(payload.get("request_id") or "")
        config, cancel_event = _prepare_prompt_optimization(payload)
        task = asyncio.create_task(_run_prompt_optimization(config, payload))
        if request_id:
            _register_optimizer_task(request_id, task, cancel_event)
        formatted = await task
        return web.json_response({"prompt": formatted})
    except asyncio.CancelledError:
        return web.json_response({"error": "提示词优化已取消"}, status=499)
    except Exception as error:
        return web.json_response({"error": str(error)}, status=400)
    finally:
        if request_id:
            _ACTIVE_REQUESTS.pop(request_id, None)
            _ACTIVE_CANCEL_EVENTS.pop(request_id, None)


async def start_prompt_optimization(request):
    """Start a long optimization without holding a hosted reverse-proxy request open."""
    try:
        payload = await request.json()
        request_id = str(payload.get("request_id") or "")
        if not request_id:
            raise ValueError("提示词优化请求缺少 request_id")
        config, cancel_event = _prepare_prompt_optimization(payload)
        task = asyncio.create_task(_run_prompt_optimization(config, payload))
        old_job = _ASYNC_OPTIMIZER_JOBS.pop(request_id, None)
        if old_job is not None:
            old_job.cancel()
        _ASYNC_OPTIMIZER_JOBS[request_id] = task
        _register_optimizer_task(request_id, task, cancel_event)
        return web.json_response({"request_id": request_id, "status": "running"}, status=202)
    except Exception as error:
        return web.json_response({"error": str(error)}, status=400)


async def prompt_optimization_status(request):
    request_id = str(request.query.get("request_id") or "")
    task = _ASYNC_OPTIMIZER_JOBS.get(request_id)
    if task is None:
        return web.json_response({"error": "找不到提示词优化任务"}, status=404)
    if not task.done():
        return web.json_response({"status": "running"})
    _ASYNC_OPTIMIZER_JOBS.pop(request_id, None)
    _ACTIVE_REQUESTS.pop(request_id, None)
    _ACTIVE_CANCEL_EVENTS.pop(request_id, None)
    try:
        return web.json_response({"status": "success", "prompt": task.result()})
    except asyncio.CancelledError:
        return web.json_response({"error": "提示词优化已取消"}, status=499)
    except Exception as error:
        return web.json_response({"error": str(error)}, status=400)


async def cancel_prompt_optimization(request):
    payload = await request.json()
    request_id = str(payload.get("request_id") or "")
    task = _ACTIVE_REQUESTS.pop(request_id, None)
    async_job = _ASYNC_OPTIMIZER_JOBS.pop(request_id, None)
    cancel_event = _ACTIVE_CANCEL_EVENTS.pop(request_id, None)
    if cancel_event is not None:
        cancel_event.set()
    if task is not None:
        task.cancel()
    if async_job is not None and async_job is not task:
        async_job.cancel()
    return web.json_response({"cancelled": task is not None or async_job is not None or cancel_event is not None})


def register_prompt_optimizer_routes() -> bool:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return True
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return False
    routes = instance.routes
    routes.get("/goohai/minimax-h3/prompt-optimizer/config")(get_prompt_optimizer_config)
    routes.get("/goohai/minimax-h3/prompt-optimizer/models")(list_prompt_optimizer_models)
    routes.post("/goohai/minimax-h3/prompt-optimizer/config")(save_prompt_optimizer_config)
    routes.post("/goohai/minimax-h3/prompt-optimizer/optimize")(optimize_prompt)
    routes.post("/goohai/minimax-h3/prompt-optimizer/start")(start_prompt_optimization)
    routes.get("/goohai/minimax-h3/prompt-optimizer/status")(prompt_optimization_status)
    routes.post("/goohai/minimax-h3/prompt-optimizer/cancel")(cancel_prompt_optimization)
    _ROUTES_REGISTERED = True
    return True


register_prompt_optimizer_routes()
