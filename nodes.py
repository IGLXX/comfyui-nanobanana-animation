"""
ComfyUI-LumaVeilPreview
-----------------------
Single minimal preview node featuring the Luma Veil hexagonal chromatic
dot-wave animation and luminance-driven reveal
of the exact original full-resolution decoded output right inside the same node.
No separate save node required.
"""

import io as pyio
import logging
import os
import random

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.patcher_extension
import folder_paths
import latent_preview

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    web = None
    PromptServer = None

WRAPPER_KEY = "luma_veil_preview"
EVENT_NAME = "luma_veil_preview"


def _resolve_safe_image_path(filename, subfolder, folder_type):
    if not filename or os.path.basename(filename) != filename:
        return None
    if folder_type == "temp":
        base_dir = os.path.realpath(folder_paths.get_temp_directory())
    elif folder_type == "output":
        base_dir = os.path.realpath(folder_paths.get_output_directory())
    else:
        return None
    sub = (subfolder or "").strip().lstrip("/\\")
    candidate = os.path.realpath(os.path.join(base_dir, sub, filename))
    if not candidate.startswith(base_dir + os.sep) and candidate != base_dir:
        return None
    return candidate if os.path.isfile(candidate) else None


if PromptServer is not None and web is not None and hasattr(PromptServer, "instance") and PromptServer.instance is not None:
    if not PromptServer.instance.app.router.frozen:
        @PromptServer.instance.routes.post("/luma_veil/save_output")
        async def luma_veil_save_output(request):
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

            src_path = _resolve_safe_image_path(
                body.get("filename"),
                body.get("subfolder", ""),
                body.get("type", "temp"),
            )
            if src_path is None:
                return web.json_response({"ok": False, "error": "Source image not found"}, status=404)

            raw_prefix = str(body.get("prefix") or "LumaVeil").strip()
            safe_prefix = "".join(c for c in raw_prefix if c.isalnum() or c in ("-", "_", "/", " ")).strip() or "LumaVeil"

            try:
                with Image.open(src_path) as im:
                    img = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im.copy()
                w, h = img.size
                out_dir = folder_paths.get_output_directory()
                full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                    safe_prefix, out_dir, w, h
                )
                out_file = f"{filename}_{counter:05}_.png"
                img.save(os.path.join(full_output_folder, out_file), format="PNG", compress_level=4)
                return web.json_response({
                    "ok": True,
                    "filename": out_file,
                    "subfolder": subfolder,
                })
            except Exception as e:
                logging.warning(f"[LumaVeilPreview] save_output failed: {e}")
                return web.json_response({"ok": False, "error": str(e)}, status=500)


def _suppressed_preview_image(self_, preview_format, x0):
    return None


def _send_event(payload):
    if PromptServer is None or not hasattr(PromptServer, "instance") or PromptServer.instance is None:
        return
    try:
        PromptServer.instance.send_sync(EVENT_NAME, payload, PromptServer.instance.client_id)
    except Exception as e:
        logging.warning(f"[LumaVeilPreview] failed to send UI event: {e}")


def _normalize_packed_x0(x0, latent_shapes):
    if hasattr(x0, "is_nested") and x0.is_nested:
        x0 = x0.unbind()[0]
    if latent_shapes and len(latent_shapes) > 0:
        target = latent_shapes[0]
        if x0.ndim == 3 and len(target) >= 3:
            cut = 1
            for d in target[1:]:
                cut *= int(d)
            x0 = x0[:, :, :cut].reshape([x0.shape[0]] + list(target)[1:])
    return x0


def _decode_original_with_vae(vae, latent, latent_shapes):
    """Exact same full-resolution decode as ComfyUI's VAEDecode node."""
    z = _normalize_packed_x0(latent, latent_shapes)
    images = vae.decode(z)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    arr = np.clip(255.0 * images[0].detach().cpu().float().numpy(), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _save_temp_png(pil_img, prefix="LumaVeil"):
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    temp_dir = folder_paths.get_temp_directory()
    os.makedirs(temp_dir, exist_ok=True)
    rand = "".join(random.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(8))
    filename = f"{prefix}_{rand}.png"
    pil_img.save(os.path.join(temp_dir, filename), format="PNG", compress_level=1)
    return {
        "filename": filename,
        "subfolder": "",
        "type": "temp",
    }


def _prompt_has_image_output_node(prompt):
    """Detect whether the current prompt contains a downstream SaveImage/PreviewImage/output node."""
    if not isinstance(prompt, dict):
        return False
    image_out_classes = {
        "SaveImage",
        "PreviewImage",
        "SaveImageWithAlpha",
        "SaveImageKJ",
        "PreviewImageOrMask",
        "ImageAndMaskPreview",
    }
    for node_data in prompt.values():
        if not isinstance(node_data, dict):
            continue
        cls_type = node_data.get("class_type", "")
        if cls_type in image_out_classes:
            return True
    return False


class _LumaVeilPreviewWrapper:
    def __init__(self, node_id, display_node_id=None, prompt=None, suppress_default=True):
        self.node_id = str(node_id) if node_id is not None else None
        self.display_node_id = str(display_node_id) if display_node_id is not None else self.node_id
        self.prompt = prompt
        self.suppress_default = bool(suppress_default)

    def _emit(self, payload):
        if self.node_id is None:
            return
        msg = dict(payload)
        msg["node_id"] = self.node_id
        msg["display_node_id"] = self.display_node_id
        _send_event(msg)

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        original_callback = callback
        total_steps = max(0, len(sigmas) - 1) if sigmas is not None else 0

        # Estimate output aspect ratio so the Luma Veil card matches the generated shape
        est_w, est_h = None, None
        try:
            init_lat = _normalize_packed_x0(noise, latent_shapes)
            if init_lat.ndim >= 4:
                est_h = int(init_lat.shape[-2]) * 8
                est_w = int(init_lat.shape[-1]) * 8
        except Exception:
            pass

        expect_executed = _prompt_has_image_output_node(self.prompt)

        # Start Luma Veil animation immediately when sampling starts
        self._emit({
            "phase": "loading",
            "step": 0,
            "total": total_steps,
            "w": est_w,
            "h": est_h,
            "expect_executed": expect_executed,
            "reveal_duration_ms": 1280,
        })

        def new_callback(step, x0, x, total_steps_):
            self._emit({
                "phase": "progress",
                "step": step + 1,
                "total": total_steps_,
            })
            if original_callback is not None:
                original_callback(step, x0, x, total_steps_)

        prev_methods = []
        if self.suppress_default:
            targets = [latent_preview.LatentPreviewer]
            stack = list(latent_preview.LatentPreviewer.__subclasses__())
            while stack:
                cls = stack.pop()
                targets.append(cls)
                stack.extend(cls.__subclasses__())
            for cls in targets:
                if "decode_latent_to_preview_image" in cls.__dict__:
                    prev_methods.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
                    cls.decode_latent_to_preview_image = _suppressed_preview_image

        sampling_ok = False
        try:
            result = executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                new_callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )
            sampling_ok = True
            return result
        finally:
            for cls, prev in prev_methods:
                cls.decode_latent_to_preview_image = prev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if sampling_ok and not expect_executed:
                # No SaveImage/PreviewImage downstream: stop spinner cleanly
                self._emit({"phase": "idle"})


class LumaVeilPreviewOverride:
    """
    Minimal single-node Luma Veil live preview.
    Animates ONLY while sampling runs, then automatically reveals the EXACT
    original full-resolution image from your workflow's SaveImage/PreviewImage output.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Model to attach the Luma Veil preview to."}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "dynprompt": "DYNPROMPT",
                "prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "LumaVeil/preview"
    DESCRIPTION = (
        "Single-node Luma Veil live preview. Animates only while running, then reveals "
        "the exact original full-resolution decoded output from your workflow inside this node."
    )

    def apply(self, model, unique_id=None, dynprompt=None, prompt=None):
        display_node_id = (
            dynprompt.get_display_node_id(unique_id)
            if (dynprompt is not None and unique_id is not None)
            else unique_id
        )
        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            WRAPPER_KEY,
            _LumaVeilPreviewWrapper(
                node_id=unique_id,
                display_node_id=display_node_id,
                prompt=prompt,
                suppress_default=True,
            ),
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "LumaVeilPreviewOverride": LumaVeilPreviewOverride,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LumaVeilPreviewOverride": "Luma Veil Preview",
}
