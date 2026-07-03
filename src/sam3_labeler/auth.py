import secrets
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from sam3_labeler.config import Settings, get_settings


_hits: dict[str, deque[float]] = defaultdict(deque)


def require_api_key(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not any(secrets.compare_digest(token, key) for key in settings.parsed_api_keys):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    _rate_limit(token, settings, request)
    return token


def _rate_limit(token: str, settings: Settings, request: Request) -> None:
    now = time.time()
    window = _hits[token]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= settings.request_limit_per_minute:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded")
    window.append(now)
    request.state.api_key = token

