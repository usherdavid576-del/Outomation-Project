"""Local LLM via llama.cpp: downloaded and cached through Hugging Face, chat-template aware, streaming."""
from __future__ import annotations

import contextlib
import glob
import logging
import os
import threading
from collections.abc import Iterator


def _preload_pip_cuda_libs() -> None:
    """Make CUDA-12 llama.cpp wheels work when CUDA 12 comes from pip rather than the system.

    Prebuilt CUDA wheels link against libcudart.so.12 / libcublas.so.12. On machines whose system CUDA
    is a different major version (e.g. newer Colab images) those libraries can be installed with
    `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12`, but pip's folders are not on the dynamic
    loader's search path. Loading them by full path first lets libllama.so find them.
    """
    try:
        import nvidia  # namespace package provided by the nvidia-*-cu12 wheels
    except ImportError:
        return
    import ctypes

    patterns = ("cuda_runtime/lib/libcudart.so.*", "cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*")
    for base in list(getattr(nvidia, "__path__", [])):
        for pattern in patterns:
            for path in sorted(glob.glob(os.path.join(base, pattern))):
                with contextlib.suppress(OSError):
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


# Imported after _preload_pip_cuda_libs is defined so the CUDA search runs before llama_cpp loads.
from .config import CONFIG  # noqa: E402

log = logging.getLogger(__name__)

_llm = None  # llama_cpp.Llama, loaded on first use
_load_lock = threading.Lock()
_generate_lock = threading.Lock()  # a llama.cpp context must not be used by two threads at once


def get_llm():
    """Load the model on first use.

    llama_cpp is imported here, not at module import, so retrieval, evaluation and the test suite
    work without a llama.cpp build installed.
    """
    global _llm
    with _load_lock:
        if _llm is None:
            _preload_pip_cuda_libs()
            from llama_cpp import Llama

            kwargs = dict(n_ctx=CONFIG.n_ctx, n_gpu_layers=CONFIG.n_gpu_layers, verbose=False)
            if CONFIG.n_threads > 0:
                kwargs["n_threads"] = CONFIG.n_threads
            if CONFIG.llm_path:
                _llm = Llama(model_path=CONFIG.llm_path, **kwargs)
            else:
                # Downloads once into the Hugging Face cache (resumable, integrity-checked).
                _llm = Llama.from_pretrained(repo_id=CONFIG.llm_repo, filename=CONFIG.llm_file, **kwargs)
            log.info("LLM ready (n_ctx=%d, gpu_layers=%d)", CONFIG.n_ctx, CONFIG.n_gpu_layers)
    return _llm


def count_tokens(text: str) -> int:
    return len(get_llm().tokenize(text.encode("utf-8"), add_bos=False))


def chat_stream(user_message: str, max_tokens: int, temperature: float) -> Iterator[str]:
    """Stream the reply to a single user turn.

    create_chat_completion applies the model's own chat template from the GGUF metadata
    (for Mistral: [INST] ... [/INST]). Mistral's template has no system role, so all
    instructions go in the user message.
    """
    llm = get_llm()
    with _generate_lock:
        for part in llm.create_chat_completion(
            messages=[{"role": "user", "content": user_message}],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        ):
            text = part["choices"][0].get("delta", {}).get("content")
            if text:
                yield text


def chat(user_message: str, max_tokens: int, temperature: float) -> str:
    return "".join(chat_stream(user_message, max_tokens, temperature))
