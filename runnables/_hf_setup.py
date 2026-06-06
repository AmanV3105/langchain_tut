import os

import httpx
from huggingface_hub import set_async_client_factory, set_client_factory
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint


_SSL_CONFIGURED = False


def configure_huggingface_ssl() -> None:
    global _SSL_CONFIGURED
    if _SSL_CONFIGURED:
        return

    ca_bundle = (
        os.getenv("HF_SSL_CERT_FILE")
        or os.getenv("SSL_CERT_FILE")
        or os.getenv("REQUESTS_CA_BUNDLE")
        or os.getenv("CURL_CA_BUNDLE")
    )
    disable_verify = os.getenv("HF_DISABLE_SSL_VERIFY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    verify: str | bool = ca_bundle if ca_bundle else (False if disable_verify else True)

    if verify is not True:
        set_client_factory(
            lambda: httpx.Client(
                follow_redirects=True,
                timeout=None,
                verify=verify,
            )
        )
        set_async_client_factory(
            lambda: httpx.AsyncClient(
                follow_redirects=True,
                timeout=None,
                verify=verify,
            )
        )

    _SSL_CONFIGURED = True


def create_chat_model(repo_id: str = "Qwen/Qwen3-Coder-Next", **endpoint_kwargs) -> ChatHuggingFace:
    configure_huggingface_ssl()
    llm = HuggingFaceEndpoint(repo_id=repo_id, **endpoint_kwargs)
    return ChatHuggingFace(llm=llm)
