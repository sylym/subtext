# Copyright (c) 2025 The SubText Project Contributors
# SubText is licensed under Mulan PubL v2.
# You can use this software according to the terms and conditions of the Mulan PubL v2.
# You may obtain a copy of Mulan PubL v2 at:
#          http://license.coscl.org.cn/MulanPubL-2.0
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PubL v2 for more details.

import uvicorn
import os
import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Optional, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from workflows.base import StegoProcessor

import torch._dynamo
torch._dynamo.config.cache_size_limit = 64


MODEL_PATH = os.getenv("MODEL_PATH", "/workspace/subtext/playground/Qwen3-4B-Instruct-2507")
GPU_UTILIZATION = 0.8
MAX_MODEL_LEN = 35736
PORT = 8001

# 并发与超时设置
MAX_CONCURRENT_TASKS = 6  # 最大并发数
TASK_TIMEOUT_SECONDS = 120 # 超时时间 (秒)

# 输入长度限制
MAX_SECRET_LENGTH = 2000
MAX_PROMPT_LENGTH = 1000
MAX_PASSWORD_LENGTH = 100

# 默认密码配置
DEFAULT_PASSWORD = "default_stego_password"


def get_ipaddr(request):
    if "x-real-ip" in request.headers:
        return request.headers["x-real-ip"]
    elif "X_FORWARDED_FOR" in request.headers:
        return request.headers["X_FORWARDED_FOR"]
    else:
        if not request.client or not request.client.host:
            return "127.0.0.1"
        return request.client.host


limiter = Limiter(key_func=get_ipaddr)
concurrency_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
processor: Optional[StegoProcessor] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor
    processor = StegoProcessor(
        model_path=MODEL_PATH,
        gpu_memory_utilization=GPU_UTILIZATION,
        max_model_len=MAX_MODEL_LEN
    )
    await processor.start()
    yield
    if processor:
        await processor.stop()
app = FastAPI(
    title="LLM Steganography API (Streaming)",
    description="High-concurrency Streaming API for embedding secret data. Uses Server-Sent Events (SSE) for real-time progress.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class EncodeRequest(BaseModel):
    secret_text: str = Field(..., min_length=1, max_length=MAX_SECRET_LENGTH)
    cover_prompt: str = Field(..., max_length=MAX_PROMPT_LENGTH)
    password: str = Field("", max_length=MAX_PASSWORD_LENGTH)
    auto_adg_thresholds: bool = Field(True)
    auto_complete: bool = Field(True)
    encode_mode: int = Field(0)

class DecodeRequest(BaseModel):
    stego_text: str = Field(..., max_length=MAX_MODEL_LEN)
    cover_prompt: str = Field("", max_length=MAX_PROMPT_LENGTH)
    password: str = Field("", max_length=MAX_PASSWORD_LENGTH)


async def stream_generator_wrapper(generator_func, request: Request, *args, **kwargs) -> AsyncGenerator[str, None]:
    """
    通用流式包装器

    协议说明 (JSON):
    s (status): 0=Progress, 1=StreamContent, 2=Finished, 3=Error
    p (percent): 仅在 s=0 时存在 (float)
    c (content): 仅在 s=1 时存在 (string, fragment)
    r (result): 仅在 s=2 时存在 (string, full text)
    d (detail): 仅在 s=3 时存在 (string, error msg)
    """
    start_time = time.time()
    async with concurrency_semaphore:
        if await request.is_disconnected():
            return
        try:
            async_gen = generator_func(*args, **kwargs)
            iterator = async_gen.__aiter__()

            while True:
                next_item_task = asyncio.create_task(iterator.__anext__())

                while not next_item_task.done():
                    if await request.is_disconnected():
                        next_item_task.cancel()
                        try:
                            await next_item_task
                        except asyncio.CancelledError:
                            pass
                        return

                    if time.time() - start_time > TASK_TIMEOUT_SECONDS:
                        next_item_task.cancel()
                        error_msg = {"s": 3, "d": f"Task timed out after {TASK_TIMEOUT_SECONDS}s"}
                        yield f"data: {json.dumps(error_msg, ensure_ascii=False)}\n\n"
                        return

                    await asyncio.sleep(0.1)

                try:
                    item = next_item_task.result()
                    status = item.get("status")
                    if status == "progress":
                        compressed_payload = {
                            "s": 0,
                            "p": item.get("percent", 0)
                        }
                    elif status == "stream":
                        content = item.get("content", "")
                        if not content:
                            continue
                        compressed_payload = {
                            "s": 1,
                            "c": content,
                            "p": item.get("percent", 0)
                        }
                    elif status == "finished":
                        compressed_payload = {
                            "s": 2,
                            "r": item.get("result", "")
                        }
                    else:
                        continue
                    json_str = json.dumps(compressed_payload, ensure_ascii=False, separators=(',', ':'))
                    yield f"data: {json_str}\n\n"
                except StopAsyncIteration:
                    break
                except Exception:
                    error_payload = {"s": 3, "d": "Processing failed."}
                    yield f"data: {json.dumps(error_payload, ensure_ascii=False)}\n\n"
                    break

        except Exception:
            error_payload = {"s": 3, "d": "Service error."}
            yield f"data: {json.dumps(error_payload, ensure_ascii=False)}\n\n"



@app.get("/health")
async def health_check():
    """
    健康检查

    Returns:
        dict: 压缩后的状态信息
        - s (status): r (running) | f (starting_or_failed) - 服务状态
        - a (active_tasks): int - 当前活跃任务数
        - c (max_concurrency): int - 最大并发数
        - l (max_secret_length): int - 最大隐写内容长度
        - p (max_prompt_length): int - 最大提示词长度
        - w (max_password_length): int - 最大密码长度
        - m (max_model_len): int - 模型上下文窗口大小
    """
    is_running = processor and processor._is_running
    current_load = MAX_CONCURRENT_TASKS - concurrency_semaphore._value
    return {
        "s": "r" if is_running else "f",
        "a": current_load,
        "c": MAX_CONCURRENT_TASKS,
        "l": MAX_SECRET_LENGTH,
        "p": MAX_PROMPT_LENGTH,
        "w": MAX_PASSWORD_LENGTH,
        "m": MAX_MODEL_LEN
    }

@app.post("/v1/stego/encode")
@limiter.limit("1/second")
@limiter.limit("5/minute")
@limiter.limit("100/hour")
async def encode_stream(req: EncodeRequest, request: Request):
    if not processor or not processor._is_running:
        raise HTTPException(status_code=503, detail="Service initializing")

    target_func = processor.encode_prompt if req.encode_mode == 1 else processor.encode
    final_password = req.password if req.password else DEFAULT_PASSWORD

    event_generator = stream_generator_wrapper(
        target_func,
        request,
        secret_text=req.secret_text,
        cover_prompt=req.cover_prompt + "\n",
        password=final_password,
        auto_adg_thresholds=req.auto_adg_thresholds,
        auto_complete=req.auto_complete
    )

    return StreamingResponse(
        event_generator,
        media_type="text/event-stream"
    )

@app.post("/v1/stego/decode")
@limiter.limit("1/second")
@limiter.limit("5/minute")
@limiter.limit("100/hour")
async def decode_stream(req: DecodeRequest, request: Request):
    if not processor or not processor._is_running:
        raise HTTPException(status_code=503, detail="Service not ready")

    final_password = req.password if req.password else DEFAULT_PASSWORD
    if not req.cover_prompt:
        event_generator = stream_generator_wrapper(
            processor.decode_prompt,
            request,
            stego_text=req.stego_text,
            password=final_password
        )
    else:
        event_generator = stream_generator_wrapper(
            processor.decode,
            request,
            stego_text=req.stego_text,
            cover_prompt=req.cover_prompt + "\n",
            password=final_password
        )

    return StreamingResponse(
        event_generator,
        media_type="text/event-stream"
    )

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info", workers=1)