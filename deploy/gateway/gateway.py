"""MiniMax-H3 统一异步视频生成网关（火山方舟 Ark 协议兼容）

实现 Ark 异步视频任务协议，可直接作为 sub2api 的 Seedance(Ark) 类型上游接入：
  POST   /api/v3/contents/generations/tasks        创建任务
  GET    /api/v3/contents/generations/tasks/{id}   查询任务（成功时带 usage.completion_tokens 供计费）
  DELETE /api/v3/contents/generations/tasks/{id}   取消任务
  GET    /api/v3/files/{id}                        下载结果视频
  GET    /health                                   健康检查

路由：
  model 名含 fl2va → FL2VA 后端(8001)；含 ref2va → Ref2VA 后端(8002)；
  未指定时按输入自动路由（有引用素材 → ref2va，否则 fl2va）。
"""
import base64
import binascii
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

BACKEND_FL2VA = os.environ.get("GATEWAY_BACKEND_FL2VA", "http://127.0.0.1:8001")
BACKEND_REF2VA = os.environ.get("GATEWAY_BACKEND_REF2VA", "http://127.0.0.1:8002")
API_KEY = os.environ.get("GATEWAY_API_KEY", "")  # 非空则要求 Authorization: Bearer <key>
PUBLIC_BASE = os.environ.get("GATEWAY_PUBLIC_BASE", "http://127.0.0.1:8000")
TOKENS_PER_SECOND = int(os.environ.get("GATEWAY_TOKENS_PER_SECOND", "1000"))
DATA_DIR = Path(os.environ.get("GATEWAY_DATA_DIR", "/share/models/minimax/deploy/gateway/data"))
REGISTRY = DATA_DIR / "tasks.jsonl"

DATA_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="MiniMax-H3 Video Gateway", version="1.0")

# gateway task_id -> {"backend": url, "backend_task_id": id}
_tasks: dict[str, dict] = {}


def _load_registry() -> None:
    if REGISTRY.exists():
        for line in REGISTRY.read_text().splitlines():
            try:
                rec = json.loads(line)
                _tasks[rec["id"]] = {
                    "backend": rec["backend"],
                    "backend_task_id": rec.get("backend_task_id", rec["id"]),
                }
            except Exception:
                continue


_load_registry()


def _save(task_id: str, backend: str, meta: dict) -> None:
    _tasks[task_id] = {"backend": backend, "backend_task_id": meta.get("backend_task_id", task_id)}
    with REGISTRY.open("a") as f:
        f.write(json.dumps({"id": task_id, "backend": backend, "ts": time.time(), **meta}) + "\n")


def _check_auth(request: Request) -> None:
    """单密钥鉴权：接受 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。"""
    if not API_KEY:
        return
    auth = request.headers.get("authorization", "")
    xkey = request.headers.get("x-api-key", "")
    if auth == f"Bearer {API_KEY}" or xkey == API_KEY:
        return
    raise HTTPException(
        status_code=401,
        detail="invalid api key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _backend_for(model: str, n_images: int, n_videos: int, n_audios: int) -> str:
    m = (model or "").lower()
    if "ref2va" in m or "ref2av" in m:
        return BACKEND_REF2VA
    if "fl2va" in m or "fl2av" in m or "t2va" in m:
        return BACKEND_FL2VA
    return BACKEND_REF2VA if (n_videos or n_audios or n_images > 2) else BACKEND_FL2VA


async def _resolve_media(client: httpx.AsyncClient, item: dict, tmpdir: Path) -> Optional[str]:
    """把 content[] 里的媒体解析为本地文件路径，返回路径；无媒体返回 None。"""
    url = None
    if item.get("type") == "text":
        return None
    raw = item.get("image_url") or item.get("video_url") or item.get("audio_url") or item.get("url")
    if isinstance(raw, dict):
        raw = raw.get("url")
    if isinstance(raw, list) and raw:
        raw = raw[0]
    url = raw
    if not url and item.get("type") in ("image", "video", "audio"):
        raise HTTPException(status_code=400, detail=f"media item missing url: {item.get('type')}")
    if not url:
        return None

    tmpdir.mkdir(parents=True, exist_ok=True)
    if url.startswith("data:"):
        try:
            b64 = url.split(",", 1)[1]
            blob = base64.b64decode(b64, validate=False)
        except (binascii.Error, IndexError) as e:
            raise HTTPException(status_code=400, detail=f"bad data url: {e}")
        path = tmpdir / f"{uuid.uuid4().hex}.bin"
        path.write_bytes(blob)
        return str(path)
    if url.startswith("http://") or url.startswith("https://"):
        resp = await client.get(url, follow_redirects=True, timeout=120)
        resp.raise_for_status()
        ext = ".img"
        path = tmpdir / f"{uuid.uuid4().hex}{ext}"
        path.write_bytes(resp.content)
        return str(path)
    # 本地路径
    p = Path(url)
    if p.exists():
        return str(p)
    raise HTTPException(status_code=400, detail=f"media not accessible: {url}")


def _ratio_to_size(ratio: str, resolution: str) -> list[int]:
    short = 768  # H3 本地部署固定 768p（2K 需官方 Regenerate-2K API）
    try:
        w_r, h_r = (float(x) for x in ratio.replace("：", ":").split(":"))
        ar = w_r / h_r
    except Exception:
        ar = 16 / 9
    if ar >= 1:
        h, w = short, int(short * ar)
    else:
        w, h = short, int(short / ar)
    r32 = lambda x: max(256, (x + 15) // 32 * 32)
    return [r32(h), r32(w)]  # [height, width]


@app.post("/api/v3/contents/generations/tasks")
async def create_task(request: Request):
    _check_auth(request)
    body = await request.json()
    model = body.get("model", "")
    content = body.get("content") or []
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]

    prompt = " ".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required (content[].type=text)")

    tmpdir = DATA_DIR / f"media_{uuid.uuid4().hex}"
    async with httpx.AsyncClient() as client:
        images, videos, audios = [], [], []
        for c in content:
            # Ark 协议 type 为 image_url/video_url/audio_url；按携带的 url 键分类更可靠
            if c.get("video_url") is not None:
                kind = "video"
            elif c.get("audio_url") is not None:
                kind = "audio"
            else:
                kind = "image"
            p = await _resolve_media(client, c, tmpdir)
            if not p:
                continue
            if kind == "video":
                videos.append(p)
            elif kind == "audio":
                audios.append(p)
            else:
                images.append(p)

    backend = _backend_for(model, len(images), len(videos), len(audios))
    is_ref = backend == BACKEND_REF2VA
    if is_ref and not (images or videos or audios):
        raise HTTPException(
            status_code=400,
            detail="ref2va model requires reference media (image_url/video_url/audio_url) "
            "in content[]; use the FL2VA model for text-only generation",
        )

    duration = body.get("duration") or 5
    duration = max(4, min(15, float(duration)))
    num_frames = int(duration * 24)
    # 安全护栏：24GB 卡实测上限 240 帧（10s）@768p——362 帧显存不足（诚实 OOM 拒绝）。
    # 历史上 >96 帧 曾因 q8 GEMM 巨型 int32 中间缓冲触发 illegal memory access，
    # 已在 lightx2v mm_weight.py 中按行分块修复（见 README 踩坑）。
    max_frames = int(os.environ.get("GATEWAY_MAX_FRAMES", "240"))
    if num_frames > max_frames:
        num_frames = max_frames
    size = _ratio_to_size(body.get("ratio") or "16:9", body.get("resolution") or "768p")

    task_id = uuid.uuid4().hex
    save_path = f"gateway_{task_id}.mp4"

    if is_ref:
        msg: dict[str, Any] = {
            "task": "ref2av",
            "prompt": prompt,
            "seed": body.get("seed", 42),
            "num_frames": num_frames,
            "size": size,
            "save_result_path": save_path,
        }
        if images:
            msg["image_path"] = images
        if videos:
            msg["video_path"] = videos
        if audios:
            msg["audio_path"] = audios
    else:
        msg = {
            "task": "t2av",
            "prompt": prompt,
            "seed": body.get("seed", 42),
            "num_frames": num_frames,
            "size": size,
            "save_result_path": save_path,
        }
        if len(images) >= 2:
            msg.update({"task": "fl2av", "image_path": images[0], "last_frame_path": images[1]})
        elif len(images) == 1:
            msg.update({"task": "i2av", "image_path": images[0]})

    backend_t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(f"{backend}/v1/tasks/video/", json=msg)
            resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"backend error: {e.response.text[:300]}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"backend unreachable: {e}")

    resp_json = resp.json()
    lx_id = resp_json.get("task_id") or resp_json.get("id")
    _save(task_id, backend, {"backend_task_id": lx_id, "model": model, "num_frames": num_frames, "size": size})
    return JSONResponse({"id": task_id, "status": "queued", "created_at": int(time.time())})


@app.get("/api/v3/contents/generations/tasks/{task_id}")
async def get_task(task_id: str, request: Request):
    _check_auth(request)
    rec = _tasks.get(task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="task not found")
    backend, backend_task_id = rec["backend"], rec["backend_task_id"]
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{backend}/v1/tasks/{backend_task_id}/status")
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="task not found")
    resp.raise_for_status()
    s = resp.json()
    status = s.get("status", "pending")
    ark_status = {
        "pending": "queued",
        "processing": "running",
        "completed": "succeeded",
        "failed": "failed",
        "cancelled": "cancelled",
    }.get(status, status)

    out: dict[str, Any] = {"id": task_id, "status": ark_status, "created_at": int(time.time())}
    if ark_status == "failed":
        out["error"] = {"message": str(s.get("error") or s.get("message") or "generation failed")[:500]}
    if ark_status == "succeeded":
        rec_frames = s.get("num_frames") or 0
        duration = rec_frames / 24.0 if rec_frames else 5.0
        tokens = max(1, round(duration * TOKENS_PER_SECOND))
        out["content"] = {"video_url": f"{PUBLIC_BASE}/api/v3/files/{task_id}"}
        out["usage"] = {"completion_tokens": tokens}
    return JSONResponse(out)


@app.delete("/api/v3/contents/generations/tasks/{task_id}")
async def delete_task(task_id: str, request: Request):
    _check_auth(request)
    rec = _tasks.get(task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="task not found")
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.delete(f"{rec['backend']}/v1/tasks/{rec['backend_task_id']}")
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="task not found")
    resp.raise_for_status()
    return JSONResponse({"id": task_id, "status": "cancelled"})


@app.get("/api/v3/files/{task_id}")
async def get_file(task_id: str, request: Request):
    # 下载端点免鉴权：task_id 为 128 位随机 UUID，本身即访问凭证。
    # 终端用户只持有 sub2api 的 key 而非网关 key，若这里也要求鉴权，
    # sub2api 透传的 video_url 将无法被终端用户直接下载。
    rec = _tasks.get(task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="task not found")
    backend, backend_task_id = rec["backend"], rec["backend_task_id"]
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{backend}/v1/tasks/{backend_task_id}/status")
    resp.raise_for_status()
    if resp.json().get("status") != "completed":
        raise HTTPException(status_code=404, detail="task not completed")
    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.get(f"{backend}/v1/tasks/{backend_task_id}/result")
    r.raise_for_status()
    out = DATA_DIR / f"{task_id}.mp4"
    if not out.exists():
        out.write_bytes(r.content)
    return FileResponse(out, media_type="video/mp4", filename=f"{task_id}.mp4")


@app.get("/health")
async def health():
    detail = {}
    for name, base in (("fl2va", BACKEND_FL2VA), ("ref2va", BACKEND_REF2VA)):
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(f"{base}/v1/service/status")
            detail[name] = "up" if r.status_code == 200 else f"http {r.status_code}"
        except Exception as e:
            detail[name] = f"down: {str(e)[:80]}"
    return {"status": "ok" if all(v == "up" for v in detail.values()) else "degraded", "backends": detail}
