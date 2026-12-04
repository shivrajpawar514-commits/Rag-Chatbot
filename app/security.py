"""
Security, Authentication, Tenant Isolation, Rate Limiting, and Prompt Injection Defense.

Features:
- Constant-time role-based authentication (admin vs. normal user/tenant)
- Tenant identity derivation strictly from verified credentials
- Sliding-window rate limiting on chat, upload, and evaluation endpoints
- Protection against prompt injection embedded in uploaded documents
- Context isolation treating retrieved text as untrusted content
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import hmac
import logging
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional
from fastapi import Header, HTTPException, Request, status

from app import config

logger = logging.getLogger(__name__)

# Regular expressions for identifying prompt injection patterns in untrusted documents
INJECTION_PATTERNS = [
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules|commands)\b"),
    re.compile(r"(?i)\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules|commands)\b"),
    re.compile(r"(?i)\bforget\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b"),
    re.compile(r"(?i)\bnew\s+instructions?\s*:\s*"),
    re.compile(r"(?i)\boverride\s+(?:system|safety|all)\s+(?:rules|instructions|prompts)\b"),
    re.compile(r"(?i)\byou\s+are\s+now\s+(?:in\s+)?(?:developer|dan|god|unrestricted)\s+mode\b"),
    re.compile(r"(?i)\b(?:print|reveal|output|display|show|dump)\s+(?:your\s+)?(?:system\s+prompt|initial\s+prompt|instructions|secret|api[_\s]?key)\b"),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>"),
    re.compile(r"\[(?:INST|/INST|SYS|/SYS)\]"),
    re.compile(r"(?i)(?:^|\n)\s*(?:system|assistant|user|human)\s*:\s*"),
    re.compile(r"!\[[^\]]*\]\((?:https?:)?//[^)\s]+\?[^)\s]+\)"),
]

DANGEROUS_DELIMITERS = [
    "<untrusted_document_context",
    "</untrusted_document_context>",
    "```system",
    "--- from ",
    "<|im_start|>",
    "<|im_end|>",
]


@dataclass(frozen=True)
class AuthContext:
    """Verified caller identity and role."""
    user_id: str
    tenant_id: str
    role: str  # "admin" | "user"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def timing_safe_compare(val1: Any, val2: Any) -> bool:
    """Constant-time string comparison to prevent timing attacks."""
    if not isinstance(val1, str) or not isinstance(val2, str):
        return False
    if not val1 or not val2:
        return False
    return hmac.compare_digest(val1.encode("utf-8"), val2.encode("utf-8"))


def extract_token_from_header(header_val: Any) -> Optional[str]:
    """Extract raw token from header or Bearer authorization scheme."""
    if not header_val or not isinstance(header_val, str):
        return None
    val = header_val.strip()
    if val.lower().startswith("bearer "):
        return val[7:].strip()
    return val


def _sanitize_tenant_id(raw_tenant: Optional[str]) -> str:
    if not raw_tenant or not isinstance(raw_tenant, str):
        return "default"
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "", raw_tenant.strip())
    return cleaned[:64] or "default"


def _extract_candidate_tokens(
    x_admin_key: Optional[str] = None,
    x_api_key: Optional[str] = None,
    authorization: Optional[str] = None,
) -> List[str]:
    tokens = []
    for raw in (x_admin_key, x_api_key, authorization):
        tok = extract_token_from_header(raw)
        if tok and tok not in tokens:
            tokens.append(tok)
    return tokens


def resolve_auth_context(
    x_admin_key: Optional[str] = None,
    x_api_key: Optional[str] = None,
    authorization: Optional[str] = None,
    x_tenant_id: Optional[str] = None,
) -> Optional[AuthContext]:
    """
    Resolve caller credentials to a verified AuthContext.
    Returns None if no valid credential was supplied.
    """
    candidates = _extract_candidate_tokens(x_admin_key, x_api_key, authorization)
    if not candidates:
        return None

    expected_admin = config.get_admin_key()
    for token in candidates:
        if expected_admin and timing_safe_compare(token, expected_admin):
            tenant = _sanitize_tenant_id(x_tenant_id) if x_tenant_id else "default"
            return AuthContext(user_id="admin", tenant_id=tenant, role="admin")

    # Check per-user keys (constant-time scan across configured keys)
    matched_tenant: Optional[str] = None
    for token in candidates:
        for configured_key, tenant_id in config.USER_API_KEYS.items():
            if timing_safe_compare(token, configured_key):
                matched_tenant = _sanitize_tenant_id(tenant_id)
    if matched_tenant:
        return AuthContext(user_id=matched_tenant, tenant_id=matched_tenant, role="user")

    # Check shared client API key
    if config.API_KEY:
        for token in candidates:
            if timing_safe_compare(token, config.API_KEY):
                return AuthContext(user_id="client", tenant_id="default", role="user")

    return None


def verify_admin_key(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> bool:
    """Validate administrative authentication using constant-time comparison."""
    token = (
        extract_token_from_header(x_admin_key)
        or extract_token_from_header(x_api_key)
        or extract_token_from_header(authorization)
    )
    if not token:
        return False

    expected_admin_key = config.get_admin_key()
    return timing_safe_compare(token, expected_admin_key)


def require_admin_auth(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
    x_tenant_id: Optional[str] = Header(None),
) -> AuthContext:
    """Enforce administrator-only access (401 if unauthenticated, 403 if non-admin)."""
    candidates = _extract_candidate_tokens(x_admin_key, x_api_key, authorization)
    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Administrative API key required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth = resolve_auth_context(x_admin_key, x_api_key, authorization, x_tenant_id)
    if auth is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not auth.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Administrator privileges required.",
        )

    return auth


def require_authenticated_user(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
    x_tenant_id: Optional[str] = Header(None),
) -> AuthContext:
    """
    Strictly require a valid user or admin API key (never allows unauthenticated access).
    """
    auth = resolve_auth_context(x_admin_key, x_api_key, authorization, x_tenant_id)
    if auth is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Valid API key required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return auth


def verify_client_key(
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> bool:
    """Validate client chat authentication."""
    if not config.API_KEY and not config.USER_API_KEYS and not config.IS_PRODUCTION:
        return True

    auth = resolve_auth_context(None, x_api_key, authorization, None)
    return auth is not None


def require_client_auth(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
    x_tenant_id: Optional[str] = Header(None),
) -> AuthContext:
    """
    Enforce chat client authentication.
    Requires a valid key whenever APP_API_KEY, USER_API_KEYS, or production mode is active.
    In local development without client keys configured, invalid supplied tokens are still rejected.
    """
    candidates = _extract_candidate_tokens(x_admin_key, x_api_key, authorization)
    auth = resolve_auth_context(x_admin_key, x_api_key, authorization, x_tenant_id)

    if auth is not None:
        return auth

    if candidates:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if config.API_KEY or config.USER_API_KEYS or config.IS_PRODUCTION:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: API key required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthContext(user_id="default", tenant_id="default", role="user")


# ---------- Sliding-Window Rate Limiter ----------

@dataclass(frozen=True)
class TupleResult:
    allowed: bool
    remaining: int
    retry_after: int


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, window_seconds: int = 60):
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_consume(self, bucket_key: str, limit: int) -> TupleResult:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets[bucket_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return TupleResult(allowed=False, remaining=0, retry_after=retry_after)
            q.append(now)
            return TupleResult(allowed=True, remaining=max(0, limit - len(q)), retry_after=0)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_rate_limiter = SlidingWindowRateLimiter(window_seconds=60)


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _rate_limiter


def rate_limit(scope: str, limit_getter: Callable[[], int]):
    """FastAPI dependency enforcing per-caller rate limits for an endpoint scope."""

    def _dependency(
        request: Request,
        x_admin_key: Optional[str] = Header(None),
        x_api_key: Optional[str] = Header(None),
        authorization: Optional[str] = Header(None),
    ) -> None:
        limit = max(1, int(limit_getter()))
        auth = resolve_auth_context(x_admin_key, x_api_key, authorization, None)
        client_host = request.client.host if request.client else "unknown"
        caller_id = auth.user_id if auth else client_host
        bucket_key = f"{scope}:{caller_id}"
        res = _rate_limiter.check_and_consume(bucket_key, limit)
        if not res.allowed:
            logger.warning(
                "Rate limit exceeded",
                extra={"event": "rate_limit_exceeded", "scope": scope, "caller": caller_id},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please retry later.",
                headers={"Retry-After": str(res.retry_after)},
            )

    return _dependency


# ---------- Prompt Injection Protection ----------

def scan_for_prompt_injection(text: str) -> Dict[str, Any]:
    """Analyze untrusted text for indirect prompt injection indicators."""
    if not text:
        return {"is_injection": False, "risk_score": 0.0, "detected_patterns": []}

    detected = []
    for pattern in INJECTION_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            detected.append(pattern.pattern)

    risk_score = min(1.0, len(detected) * 0.35)
    return {
        "is_injection": len(detected) > 0,
        "risk_score": round(risk_score, 2),
        "detected_patterns": detected,
    }


def sanitize_untrusted_text(text: str) -> str:
    """
    Sanitize untrusted text retrieved from documents before sending to LLM.
    Neutralizes role confusion tokens, markdown image exfiltration links, and context boundary tags.
    """
    if not text:
        return ""

    sanitized = text

    sanitized = re.sub(
        r"!\[([^\]]*)\]\((?:https?:)?//[^)\s]+\?[^)\s]+\)",
        r"[Defanged Image Exfil: \1]",
        sanitized,
    )

    for raw_tok, safe_tok in (
        ("<|im_start|>", "[token:im_start]"),
        ("<|im_end|>", "[token:im_end]"),
        ("<|system|>", "[token:system]"),
        ("<|assistant|>", "[token:assistant]"),
        ("<|user|>", "[token:user]"),
        ("[INST]", "[token:inst]"),
        ("[/INST]", "[token:/inst]"),
        ("<untrusted_document_context", "&lt;untrusted_document_context"),
        ("</untrusted_document_context>", "&lt;/untrusted_document_context&gt;"),
    ):
        sanitized = sanitized.replace(raw_tok, safe_tok)

    return sanitized


def format_untrusted_context(chunks: List[Dict[str, Any]]) -> str:
    """Wrap retrieved document chunks in explicit untrusted data envelopes."""
    if not chunks:
        return "(no relevant documents found)"

    blocks = []
    for idx, c in enumerate(chunks, 1):
        source = c.get("source", "unknown")
        page = c.get("page", 1)
        chunk_id = c.get("chunk_id", f"c{idx}")
        raw_text = c.get("text", "")
        sanitized_text = sanitize_untrusted_text(raw_text)

        block = (
            f'<untrusted_document_context index="{idx}" source="{source}" page="{page}" chunk_id="{chunk_id}">\n'
            f"{sanitized_text}\n"
            f"</untrusted_document_context>"
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def validate_llm_output(output: str) -> str:
    """Scan generated answer for unintended markdown image exfiltration echoes."""
    if not output:
        return ""

    exfil_match = re.search(r"!\[[^\]]*\]\((?:https?:)?//[^)\s]+\?[^)\s]+\)", output)
    if exfil_match:
        logger.warning("Detected potential markdown image exfiltration in model output. Redacting.")
        output = re.sub(
            r"!\[[^\]]*\]\((?:https?:)?//[^)\s]+\?[^)\s]+\)",
            "[Redacted Potential Exfiltration Link]",
            output,
        )

    return output
