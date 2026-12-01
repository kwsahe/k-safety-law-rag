"""Web UI for 건설현장 중대재해-산업안전 법령 상담 챗봇.

Run:
    python web_app.py --host 127.0.0.1 --port 8200
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import mimetypes
import os
import secrets
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from fastapi import FastAPI, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT_DIR = Path(__file__).parent.resolve()
STATIC_DIR = ROOT_DIR / "web" / "static"
DB_PATH = ROOT_DIR / "data" / "chatbot_ui.sqlite3"
KST = timezone(timedelta(hours=9))
SESSION_DAYS = 7
DEFAULT_ADMIN_USERNAME = os.getenv("WEB_ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.getenv("WEB_ADMIN_PASSWORD", "")
INITIAL_ADMIN_PASSWORD = DEFAULT_ADMIN_PASSWORD or secrets.token_urlsafe(15)
ADMIN_CREATED = False
SECURE_COOKIES = os.getenv("WEB_SECURE_COOKIES", "false").lower() in {"1", "true", "yes", "on"}
ALLOW_REGISTRATION = os.getenv("WEB_ALLOW_REGISTRATION", "false").lower() in {"1", "true", "yes", "on"}
MAX_REQUEST_BYTES = int(os.getenv("WEB_MAX_REQUEST_BYTES", str(1024 * 1024)))
LOGIN_ATTEMPT_LIMIT = int(os.getenv("WEB_LOGIN_ATTEMPT_LIMIT", "5"))
LOGIN_ATTEMPT_WINDOW = int(os.getenv("WEB_LOGIN_ATTEMPT_WINDOW", "300"))
ALLOWED_HOSTS = [
    host.strip()
    for host in os.getenv("WEB_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if host.strip()
]
_LOGIN_ATTEMPTS: dict[str, list[float]] = {}
_LOGIN_ATTEMPTS_LOCK = threading.Lock()


def now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def login_attempt_key(client_ip: str, username: str) -> str:
    return f"{client_ip}:{username.casefold()}"


def login_is_rate_limited(key: str) -> bool:
    cutoff = time.monotonic() - LOGIN_ATTEMPT_WINDOW
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = [stamp for stamp in _LOGIN_ATTEMPTS.get(key, []) if stamp >= cutoff]
        if attempts:
            _LOGIN_ATTEMPTS[key] = attempts
        else:
            _LOGIN_ATTEMPTS.pop(key, None)
        return len(attempts) >= LOGIN_ATTEMPT_LIMIT


def record_login_failure(key: str) -> None:
    with _LOGIN_ATTEMPTS_LOCK:
        _LOGIN_ATTEMPTS.setdefault(key, []).append(time.monotonic())


def clear_login_failures(key: str) -> None:
    with _LOGIN_ATTEMPTS_LOCK:
        _LOGIN_ATTEMPTS.pop(key, None)


def json_dumps(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def user_facing_chat_error(exc: Exception) -> str:
    detail = str(exc)
    lowered = detail.lower()
    if "not enough memory" in lowered or "out of memory" in lowered or "modelmemoryerror" in lowered:
        return (
            "EXAONE 모델 서버의 메모리가 부족합니다. 잠시 후 다시 시도하세요. "
            "계속 발생하면 Colab 런타임을 재시작한 뒤 모델 서버 셀을 다시 실행하세요."
        )
    return f"챗봇 응답 생성 실패: {detail}"


def probe_openai_compatible(api_base: str, api_key: str, model: str, label: str) -> tuple[bool, str, list[str]]:
    """Check a Colab OpenAI-compatible server: GET /models, then a 1-token chat call if /models is missing."""
    headers = {"ngrok-skip-browser-warning": "true"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    base = api_base.rstrip("/")
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base}/models", headers=headers), timeout=5) as response:
            connected = 200 <= response.status < 300
            try:
                served = [str(item.get("id", "")) for item in json.loads(response.read() or b"{}").get("data", [])]
            except (ValueError, AttributeError):
                served = []
            return connected, f"{label} 모델 API에 연결되었습니다." if connected else f"모델 API 응답 코드: {response.status}", served
    except urllib.error.HTTPError as exc:
        if exc.code not in {404, 405}:
            return False, f"모델 API 연결 실패: HTTP {exc.code}", []
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"모델 API 연결 실패: {exc}", []

    probe_body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": "연결 확인"}], "max_tokens": 1, "temperature": 0},
        ensure_ascii=False,
    ).encode("utf-8")
    probe = urllib.request.Request(
        f"{base}/chat/completions",
        data=probe_body,
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(probe, timeout=15) as response:
            connected = 200 <= response.status < 300
            return connected, f"{label} 채팅 API에 연결되었습니다." if connected else f"모델 API 응답 코드: {response.status}", []
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"모델 API 연결 실패: {exc}", []


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    expected = hash_password(password, bytes.fromhex(salt_hex)).split("$", 2)[2]
    return hmac.compare_digest(expected, digest_hex)


def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db() -> None:
    global ADMIN_CREATED
    with get_db() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                csrf_token TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scenarios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
                overview TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '',
                workers TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scenario_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_id INTEGER NOT NULL UNIQUE REFERENCES scenarios(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                scenario_hash TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'analyzing', 'complete', 'failed')),
                analysis_json TEXT,
                raw_response TEXT,
                model_name TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scenario_analysis_edits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario_id INTEGER NOT NULL REFERENCES scenarios(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                before_json TEXT NOT NULL,
                after_json TEXT NOT NULL,
                edited_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'scenario' CHECK(mode IN ('scenario', 'general')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted_at TEXT,
                deleted_by INTEGER
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                public_payload TEXT,
                admin_payload TEXT,
                created_at TEXT NOT NULL,
                deleted_at TEXT,
                deleted_by INTEGER
            );

            CREATE TABLE IF NOT EXISTS deletion_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_type TEXT NOT NULL CHECK(target_type IN ('conversation', 'message')),
                target_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                snapshot_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS answer_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                rating TEXT NOT NULL CHECK(rating IN ('helpful', 'needs_improvement')),
                comment TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(message_id, user_id)
            );
            """
        )
        columns = {row["name"] for row in con.execute("PRAGMA table_info(conversations)").fetchall()}
        if "mode" not in columns:
            con.execute("ALTER TABLE conversations ADD COLUMN mode TEXT NOT NULL DEFAULT 'scenario'")
        if "deleted_at" not in columns:
            con.execute("ALTER TABLE conversations ADD COLUMN deleted_at TEXT")
        if "deleted_by" not in columns:
            con.execute("ALTER TABLE conversations ADD COLUMN deleted_by INTEGER")
        message_columns = {row["name"] for row in con.execute("PRAGMA table_info(messages)").fetchall()}
        if "deleted_at" not in message_columns:
            con.execute("ALTER TABLE messages ADD COLUMN deleted_at TEXT")
        if "deleted_by" not in message_columns:
            con.execute("ALTER TABLE messages ADD COLUMN deleted_by INTEGER")
        session_columns = {row["name"] for row in con.execute("PRAGMA table_info(sessions)").fetchall()}
        if "csrf_token" not in session_columns:
            con.execute("ALTER TABLE sessions ADD COLUMN csrf_token TEXT NOT NULL DEFAULT ''")
            con.execute("UPDATE sessions SET csrf_token = lower(hex(randomblob(32))) WHERE csrf_token = ''")
        row = con.execute("SELECT id FROM users WHERE username = ?", (DEFAULT_ADMIN_USERNAME,)).fetchone()
        if row is None:
            con.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (DEFAULT_ADMIN_USERNAME, hash_password(INITIAL_ADMIN_PASSWORD), now_iso()),
            )
            ADMIN_CREATED = True


def row_to_user(row: sqlite3.Row) -> dict[str, Any]:
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


def display_page(metadata: dict[str, Any]) -> str:
    page = str(metadata.get("citation_page") or metadata.get("page") or "").strip()
    return page if page and page != "0" else "페이지 정보 없음"


def source_to_public(source: Any) -> dict[str, Any]:
    metadata = source.metadata
    law_name = str(metadata.get("law_name") or "").replace("_", " ")
    article = str(metadata.get("article") or metadata.get("annex") or "").strip()
    return {
        "source_type": metadata.get("source_type", ""),
        "law_name": law_name,
        "article": article,
        "page": display_page(metadata),
    }


def source_to_admin(source: Any) -> dict[str, Any]:
    payload = source_to_public(source)
    payload["score"] = source.metadata.get("score", 0.0)
    payload["metadata"] = source.metadata
    payload["content"] = source.content
    return payload


def build_cli_output(
    answer: str,
    sources: list[Any],
    elapsed_ms: int,
    model_name: str,
    question: str = "",
    citation_check: dict[str, Any] | None = None,
    graph_trace: dict[str, Any] | None = None,
) -> str:
    lines = ["[질문]", question, "", "[답변]", answer, "", "[참고 근거]"] if question else ["[답변]", answer, "", "[참고 근거]"]
    for index, doc in enumerate(sources, start=1):
        metadata = doc.metadata
        source_type = metadata.get("source_type", "")
        law_name = metadata.get("law_name", "")
        article = metadata.get("article", "")
        page = display_page(metadata)
        score = metadata.get("score", 0.0)
        label = f"{law_name} {article}".strip()
        lines.append(f"  {index}. [{source_type}] {label} {page} score={score}")
    if citation_check:
        lines.extend(
            [
                "",
                "[출처 검증]",
                f"- 상태: {str(citation_check.get('status', '')).upper()}",
                f"- 요약: {citation_check.get('summary', '')}",
            ]
        )
        for warning in citation_check.get("warnings", []):
            lines.append(f"- 경고: {warning}")
        for missing in citation_check.get("missing_required", []):
            lines.append(f"- 필수 근거 누락: {missing.get('label', '')} ({missing.get('law_name', '')} {missing.get('ref', '')})")
        for unsupported in citation_check.get("unsupported", []):
            lines.append(f"- 미검증 출처: {unsupported.get('label', '')}")
    if graph_trace:
        lines.extend(
            [
                "",
                "[질문 그래프]",
                f"- 범위: {graph_trace.get('scope', '')}",
                f"- 의도: {graph_trace.get('intent', '')}",
                f"- 경로: {graph_trace.get('route', '')}",
                f"- 실행 방식: {'결정형 법령 규칙 (LLM 미호출)' if graph_trace.get('execution') == 'deterministic_legal_rule' else 'RAG 검색 + LLM 생성'}",
                f"- 응답 캐시: {'사용' if graph_trace.get('cache_used') else '사용 안 함'}",
                f"- 질문 식별 키: {graph_trace.get('cache_key', '')}",
                f"- 실행 노드: {' -> '.join(graph_trace.get('nodes', []))}",
            ]
        )
    lines.extend(["", f"모델명: {model_name}", f"응답 시간: {elapsed_ms}ms"])
    return "\n".join(lines)


class WebAppHandler(BaseHTTPRequestHandler):
    server_version = "KSafetyLawRAG/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stdout.write("%s - %s\n" % (self.address_string(), format % args))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in {"/", "/general"}:
            self.serve_file(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            self.serve_file(STATIC_DIR / path.removeprefix("/static/"))
            return
        if path == "/api/me":
            user = self.current_user()
            self.send_json(
                {
                    "user": row_to_user(user) if user else None,
                    "csrf_token": user.get("_csrf_token", "") if user else "",
                    "registration_enabled": ALLOW_REGISTRATION,
                }
            )
            return
        if path == "/api/conversations":
            self.require_user(self.handle_list_conversations)
            return
        if path.startswith("/api/conversations/"):
            self.require_user(lambda user: self.handle_get_conversation(user, path))
            return
        if path == "/api/scenario":
            self.require_user(self.handle_get_scenario)
            return
        if path == "/api/admin/dashboard":
            self.require_admin(self.handle_admin_dashboard)
            return
        if path == "/api/admin/health":
            self.require_admin(self.handle_admin_health)
            return
        if path == "/api/admin/health/llm":
            target = parse_qs(parsed.query).get("target", [""])[0]
            self.require_admin(lambda user: self.handle_admin_llm_check(user, target))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/login":
            self.handle_login()
            return
        if path == "/api/register":
            self.handle_register()
            return
        if path == "/api/logout":
            self.handle_logout()
            return
        if path == "/api/conversations":
            self.require_user(self.handle_create_conversation)
            return
        if path == "/api/chat":
            self.require_user(self.handle_chat)
            return
        if path == "/api/scenario":
            self.require_user(self.handle_save_scenario)
            return
        if path == "/api/scenario/analyze":
            self.require_user(self.handle_analyze_scenario)
            return
        if path.startswith("/api/messages/") and path.endswith("/feedback"):
            self.require_user(lambda user: self.handle_feedback(user, path))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_PATCH(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/scenario/analysis":
            self.require_user(self.handle_update_scenario_analysis)
            return
        if path.startswith("/api/conversations/"):
            self.require_user(lambda user: self.handle_update_conversation(user, path))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path.startswith("/api/messages/"):
            self.require_user(lambda user: self.handle_delete_message(user, path))
            return
        if path.startswith("/api/conversations/"):
            self.require_user(lambda user: self.handle_delete_conversation(user, path))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def serve_file(self, path: Path) -> None:
        try:
            resolved = path.resolve()
            resolved.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not resolved.exists() or not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        data = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json_dumps(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def set_session_cookie(self, token: str, expires_at: datetime) -> None:
        cookie = SimpleCookie()
        cookie["ksafety_session"] = token
        cookie["ksafety_session"]["path"] = "/"
        cookie["ksafety_session"]["httponly"] = True
        cookie["ksafety_session"]["samesite"] = "Lax"
        if SECURE_COOKIES:
            cookie["ksafety_session"]["secure"] = True
        cookie["ksafety_session"]["expires"] = expires_at.strftime("%a, %d %b %Y %H:%M:%S GMT")
        self.send_header("Set-Cookie", cookie.output(header="").strip())

    def clear_session_cookie(self) -> None:
        cookie = SimpleCookie()
        cookie["ksafety_session"] = ""
        cookie["ksafety_session"]["path"] = "/"
        cookie["ksafety_session"]["httponly"] = True
        cookie["ksafety_session"]["samesite"] = "Lax"
        if SECURE_COOKIES:
            cookie["ksafety_session"]["secure"] = True
        cookie["ksafety_session"]["expires"] = "Thu, 01 Jan 1970 00:00:00 GMT"
        self.send_header("Set-Cookie", cookie.output(header="").strip())

    def current_user(self) -> dict[str, Any] | None:
        cookie_header = self.headers.get("Cookie", "")
        cookie = SimpleCookie(cookie_header)
        morsel = cookie.get("ksafety_session")
        if morsel is None or not morsel.value:
            return None
        with get_db() as con:
            row = con.execute(
                """
                SELECT users.id, users.username, users.role, sessions.csrf_token
                FROM sessions
                JOIN users ON users.id = sessions.user_id
                WHERE sessions.token = ? AND sessions.expires_at > ?
                """,
                (morsel.value, now_iso()),
            ).fetchone()
        if row is None:
            return None
        user = row_to_user(row)
        user["_csrf_token"] = row["csrf_token"]
        return user

    def require_user(self, handler: Any) -> None:
        user = self.current_user()
        if user is None:
            self.send_json({"error": "로그인이 필요합니다."}, HTTPStatus.UNAUTHORIZED)
            return
        handler(user)

    def require_admin(self, handler: Any) -> None:
        user = self.current_user()
        if user is None:
            self.send_json({"error": "로그인이 필요합니다."}, HTTPStatus.UNAUTHORIZED)
            return
        if user.get("role") != "admin":
            self.send_json({"error": "관리자 권한이 필요합니다."}, HTTPStatus.FORBIDDEN)
            return
        handler(user)

    def handle_login(self) -> None:
        data = self.read_json()
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
        client_ip = str(getattr(self, "client_address", ("unknown", 0))[0])
        attempt_key = login_attempt_key(client_ip, username)
        if login_is_rate_limited(attempt_key):
            self.send_json(
                {"error": "로그인 시도가 너무 많습니다. 잠시 후 다시 시도하세요."},
                HTTPStatus.TOO_MANY_REQUESTS,
            )
            return
        with get_db() as con:
            row = con.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                record_login_failure(attempt_key)
                self.send_json({"error": "아이디 또는 비밀번호가 올바르지 않습니다."}, HTTPStatus.UNAUTHORIZED)
                return
            clear_login_failures(attempt_key)
            token = secrets.token_urlsafe(32)
            csrf_token = secrets.token_urlsafe(32)
            expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
            con.execute(
                "INSERT INTO sessions (token, user_id, csrf_token, expires_at, created_at) VALUES (?, ?, ?, ?, ?)",
                (token, row["id"], csrf_token, expires.isoformat(timespec="seconds"), now_iso()),
            )
        body = json_dumps({"user": row_to_user(row), "csrf_token": csrf_token})
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.set_session_cookie(token, expires)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_register(self) -> None:
        if not ALLOW_REGISTRATION:
            self.send_json(
                {"error": "현재 회원가입이 비활성화되어 있습니다. 관리자에게 계정 생성을 요청하세요."},
                HTTPStatus.FORBIDDEN,
            )
            return
        data = self.read_json()
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
        if len(username) < 3 or len(password) < 10:
            self.send_json({"error": "아이디는 3자 이상, 비밀번호는 10자 이상이어야 합니다."}, HTTPStatus.BAD_REQUEST)
            return
        with get_db() as con:
            try:
                con.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'user', ?)",
                    (username, hash_password(password), now_iso()),
                )
            except sqlite3.IntegrityError:
                self.send_json({"error": "이미 존재하는 아이디입니다."}, HTTPStatus.CONFLICT)
                return
        self.send_json({"ok": True})

    def handle_logout(self) -> None:
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        morsel = cookie.get("ksafety_session")
        if morsel is not None:
            with get_db() as con:
                con.execute("DELETE FROM sessions WHERE token = ?", (morsel.value,))
        body = json_dumps({"ok": True})
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.clear_session_cookie()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_list_conversations(self, user: dict[str, Any]) -> None:
        with get_db() as con:
            rows = con.execute(
                """
                SELECT c.id, c.title, c.mode, c.created_at, c.updated_at
                FROM conversations c
                WHERE c.user_id = ?
                  AND c.deleted_at IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM messages m
                      WHERE m.conversation_id = c.id AND m.deleted_at IS NULL
                  )
                ORDER BY c.updated_at DESC
                """,
                (user["id"],),
            ).fetchall()
        self.send_json({"conversations": [dict(row) for row in rows]})

    def handle_create_conversation(self, user: dict[str, Any]) -> None:
        data = self.read_json()
        title = str(data.get("title", "")).strip() or "새 상담"
        mode = str(data.get("mode", "scenario")).strip()
        if mode not in {"scenario", "general"}:
            mode = "scenario"
        ts = now_iso()
        with get_db() as con:
            cur = con.execute(
                "INSERT INTO conversations (user_id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (user["id"], title[:80], mode, ts, ts),
            )
            conversation_id = cur.lastrowid
        self.send_json({"conversation": {"id": conversation_id, "title": title[:80], "mode": mode, "created_at": ts, "updated_at": ts}})

    def handle_get_conversation(self, user: dict[str, Any], path: str) -> None:
        conversation_id = self.parse_conversation_id(path)
        if conversation_id is None:
            self.send_json({"error": "잘못된 상담 ID입니다."}, HTTPStatus.BAD_REQUEST)
            return
        with get_db() as con:
            conv = con.execute(
                """
                SELECT id, title, mode, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL
                """,
                (conversation_id, user["id"]),
            ).fetchone()
            if conv is None:
                self.send_json({"error": "상담을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
                return
            messages = con.execute(
                """
                SELECT m.id, m.role, m.content, m.public_payload, m.admin_payload, m.created_at,
                       f.rating AS feedback_rating, f.comment AS feedback_comment
                FROM messages m
                LEFT JOIN answer_feedback f ON f.message_id = m.id AND f.user_id = ?
                WHERE m.conversation_id = ? AND m.deleted_at IS NULL
                ORDER BY m.id
                """,
                (user["id"], conversation_id),
            ).fetchall()
        payload_messages = []
        for msg in messages:
            payload = json.loads(msg["admin_payload"] if user["role"] == "admin" and msg["admin_payload"] else msg["public_payload"] or "{}")
            payload_messages.append(
                {
                    "id": msg["id"],
                    "role": msg["role"],
                    "content": msg["content"],
                    "payload": payload,
                    "feedback": {
                        "rating": msg["feedback_rating"],
                        "comment": msg["feedback_comment"] or "",
                    } if msg["feedback_rating"] else None,
                    "created_at": msg["created_at"],
                }
            )
        self.send_json({"conversation": dict(conv), "messages": payload_messages})

    def parse_conversation_id(self, path: str) -> int | None:
        try:
            return int(path.rstrip("/").rsplit("/", 1)[1])
        except (ValueError, IndexError):
            return None

    def parse_message_id(self, path: str) -> int | None:
        try:
            return int(path.rstrip("/").rsplit("/", 1)[1])
        except (ValueError, IndexError):
            return None

    def parse_feedback_message_id(self, path: str) -> int | None:
        parts = [part for part in path.split("/") if part]
        try:
            return int(parts[2]) if len(parts) == 4 and parts[3] == "feedback" else None
        except (ValueError, IndexError):
            return None

    def handle_feedback(self, user: dict[str, Any], path: str) -> None:
        message_id = self.parse_feedback_message_id(path)
        if message_id is None:
            self.send_json({"error": "잘못된 메시지 ID입니다."}, HTTPStatus.BAD_REQUEST)
            return
        data = self.read_json()
        rating = str(data.get("rating", "")).strip()
        comment = str(data.get("comment", "")).strip()[:500]
        if rating not in {"helpful", "needs_improvement"}:
            self.send_json({"error": "올바른 평가를 선택하세요."}, HTTPStatus.BAD_REQUEST)
            return
        ts = now_iso()
        with get_db() as con:
            message = con.execute(
                """
                SELECT m.id
                FROM messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = ? AND m.role = 'assistant' AND c.user_id = ?
                  AND m.deleted_at IS NULL AND c.deleted_at IS NULL
                """,
                (message_id, user["id"]),
            ).fetchone()
            if message is None:
                self.send_json({"error": "평가할 답변을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
                return
            con.execute(
                """
                INSERT INTO answer_feedback (message_id, user_id, rating, comment, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id, user_id) DO UPDATE SET
                    rating = excluded.rating,
                    comment = excluded.comment,
                    updated_at = excluded.updated_at
                """,
                (message_id, user["id"], rating, comment, ts, ts),
            )
        self.send_json({"feedback": {"message_id": message_id, "rating": rating, "comment": comment, "updated_at": ts}})

    def handle_admin_dashboard(self, user: dict[str, Any]) -> None:
        del user
        with get_db() as con:
            totals = {
                "users": con.execute("SELECT COUNT(*) FROM users").fetchone()[0],
                "conversations": con.execute(
                    """
                    SELECT COUNT(*)
                    FROM conversations c
                    WHERE c.deleted_at IS NULL
                      AND EXISTS (
                          SELECT 1
                          FROM messages m
                          WHERE m.conversation_id = c.id AND m.deleted_at IS NULL
                      )
                    """
                ).fetchone()[0],
                "answers": con.execute("SELECT COUNT(*) FROM messages WHERE role = 'assistant' AND deleted_at IS NULL").fetchone()[0],
            }
            rows = con.execute(
                "SELECT admin_payload, created_at FROM messages WHERE role = 'assistant' AND deleted_at IS NULL ORDER BY id DESC LIMIT 500"
            ).fetchall()
            feedback_rows = con.execute(
                """
                SELECT f.rating, f.comment, f.updated_at, u.username, m.content, c.title
                FROM answer_feedback f
                JOIN users u ON u.id = f.user_id
                JOIN messages m ON m.id = f.message_id
                JOIN conversations c ON c.id = m.conversation_id
                ORDER BY f.updated_at DESC LIMIT 8
                """
            ).fetchall()
            feedback_count_rows = con.execute(
                "SELECT rating, COUNT(*) AS count FROM answer_feedback GROUP BY rating"
            ).fetchall()

        citation_counts = {"pass": 0, "warn": 0, "fail": 0, "unknown": 0}
        elapsed_values: list[int] = []
        intent_counts: dict[str, int] = {}
        model_name = ""
        for row in rows:
            try:
                payload = json.loads(row["admin_payload"] or "{}")
            except json.JSONDecodeError:
                payload = {}
            status = str((payload.get("citation_check") or {}).get("status") or "unknown")
            citation_counts[status if status in citation_counts else "unknown"] += 1
            elapsed = payload.get("elapsed_ms")
            if isinstance(elapsed, (int, float)):
                elapsed_values.append(int(elapsed))
            intent = str((payload.get("graph_trace") or {}).get("intent") or "unknown")
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
            model_name = model_name or str(payload.get("model_name") or "")

        feedback_counts = {"helpful": 0, "needs_improvement": 0}
        for row in feedback_count_rows:
            feedback_counts[row["rating"]] = row["count"]
        self.send_json(
            {
                "totals": totals,
                "quality": {
                    "citation": citation_counts,
                    "average_elapsed_ms": round(sum(elapsed_values) / len(elapsed_values)) if elapsed_values else 0,
                    "intent_counts": intent_counts,
                    "model_name": model_name,
                },
                "feedback": {
                    "counts": feedback_counts,
                    "recent": [dict(row) for row in feedback_rows],
                },
            }
        )

    def handle_admin_llm_check(self, user: dict[str, Any], target: str) -> None:
        """Check one Colab model server (EXAONE or Qwen), independent of the active LLM_PROVIDER."""
        del user
        from rag.config import EXAONE_API_BASE, EXAONE_MODEL, LLM_API_KEY, QWEN_API_BASE, QWEN_MODEL

        servers = {
            "exaone": ("EXAONE", EXAONE_API_BASE, EXAONE_MODEL, "EXAONE_API_BASE"),
            "qwen": ("Qwen", QWEN_API_BASE, QWEN_MODEL, "QWEN_API_BASE"),
        }
        if target not in servers:
            self.send_json({"error": "확인할 수 없는 모델입니다."}, HTTPStatus.BAD_REQUEST)
            return
        label, api_base, model, env_name = servers[target]
        started = time.time()
        connected, served = False, []
        if api_base:
            connected, detail, served = probe_openai_compatible(api_base, LLM_API_KEY, model, label)
        else:
            detail = f"{label} 서버 주소가 설정되지 않았습니다. .env의 {env_name}에 Colab 노트북이 출력한 주소(…/v1)를 넣고 서버를 다시 시작하세요."
        self.send_json(
            {
                "target": target,
                "label": label,
                "model": model,
                "configured": bool(api_base),
                "connected": connected,
                "served_models": served,
                "latency_ms": int((time.time() - started) * 1000),
                "detail": detail,
            }
        )

    def handle_admin_health(self, user: dict[str, Any]) -> None:
        del user
        from rag.config import CHROMA_PATH, LLM_API_BASE, LLM_API_KEY, LLM_MODEL, LLM_PROVIDER, TABLE_CHROMA_PATH

        started = time.time()
        model_connected = False
        detail = "모델 API 주소가 설정되지 않았습니다."
        if LLM_PROVIDER == "anthropic":
            try:
                import anthropic

                with anthropic.Anthropic(timeout=5.0, max_retries=0) as client:
                    client.models.retrieve(LLM_MODEL)
                model_connected = True
                detail = "Claude API에 연결되었습니다."
            except anthropic.AuthenticationError:
                detail = "Claude API 키가 유효하지 않습니다. .env의 ANTHROPIC_API_KEY를 새 키로 바꾸고 서버를 다시 시작하세요."
            except anthropic.NotFoundError:
                detail = f"Claude 모델 '{LLM_MODEL}'을(를) 찾을 수 없습니다. .env의 모델 이름을 확인하세요."
            except (anthropic.APIConnectionError, anthropic.APITimeoutError):
                detail = "Claude API 서버에 연결하지 못했습니다. 인터넷 연결을 확인하세요."
            except Exception as exc:
                detail = f"Claude API 연결 실패: {type(exc).__name__}"
        elif LLM_API_BASE:
            model_connected, detail, _ = probe_openai_compatible(LLM_API_BASE, LLM_API_KEY, LLM_MODEL, "EXAONE")

        db_ok = False
        try:
            with get_db() as con:
                con.execute("SELECT 1").fetchone()
            db_ok = True
        except sqlite3.Error:
            db_ok = False
        self.send_json(
            {
                "app": "ok",
                "database": "ok" if db_ok else "error",
                "vector_db": "ok" if CHROMA_PATH.exists() and TABLE_CHROMA_PATH.exists() else "warning",
                "model": {
                    "provider": LLM_PROVIDER,
                    "name": LLM_MODEL,
                    "configured": LLM_PROVIDER == "anthropic" or bool(LLM_API_BASE),
                    "connected": model_connected,
                    "latency_ms": int((time.time() - started) * 1000),
                    "detail": detail,
                },
            }
        )

    def handle_update_conversation(self, user: dict[str, Any], path: str) -> None:
        conversation_id = self.parse_conversation_id(path)
        if conversation_id is None:
            self.send_json({"error": "잘못된 상담 ID입니다."}, HTTPStatus.BAD_REQUEST)
            return
        data = self.read_json()
        title = str(data.get("title", "")).strip()
        if not title:
            self.send_json({"error": "상담 이름을 입력하세요."}, HTTPStatus.BAD_REQUEST)
            return
        with get_db() as con:
            cur = con.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ? AND deleted_at IS NULL",
                (title[:80], now_iso(), conversation_id, user["id"]),
            )
            if cur.rowcount == 0:
                self.send_json({"error": "상담을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
                return
            row = con.execute(
                """
                SELECT id, title, mode, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL
                """,
                (conversation_id, user["id"]),
            ).fetchone()
        self.send_json({"conversation": dict(row)})

    def handle_delete_conversation(self, user: dict[str, Any], path: str) -> None:
        conversation_id = self.parse_conversation_id(path)
        if conversation_id is None:
            self.send_json({"error": "잘못된 상담 ID입니다."}, HTTPStatus.BAD_REQUEST)
            return
        with get_db() as con:
            conv = con.execute(
                """
                SELECT id, user_id, title, mode, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL
                """,
                (conversation_id, user["id"]),
            ).fetchone()
            if conv is None:
                self.send_json({"error": "상담을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
                return
            messages = con.execute(
                """
                SELECT id, role, content, public_payload, admin_payload, created_at
                FROM messages
                WHERE conversation_id = ? AND deleted_at IS NULL
                ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()
            deleted_at = now_iso()
            snapshot = {
                "conversation": dict(conv),
                "messages": [dict(row) for row in messages],
            }
            con.execute(
                """
                INSERT INTO deletion_logs (target_type, target_id, user_id, snapshot_json, deleted_at)
                VALUES ('conversation', ?, ?, ?, ?)
                """,
                (conversation_id, user["id"], json.dumps(snapshot, ensure_ascii=False), deleted_at),
            )
            con.execute(
                "UPDATE conversations SET deleted_at = ?, deleted_by = ?, updated_at = ? WHERE id = ?",
                (deleted_at, user["id"], deleted_at, conversation_id),
            )
            con.execute(
                "UPDATE messages SET deleted_at = ?, deleted_by = ? WHERE conversation_id = ? AND deleted_at IS NULL",
                (deleted_at, user["id"], conversation_id),
            )
        self.send_json({"ok": True, "deleted_id": conversation_id})

    def handle_delete_message(self, user: dict[str, Any], path: str) -> None:
        message_id = self.parse_message_id(path)
        if message_id is None:
            self.send_json({"error": "잘못된 채팅 ID입니다."}, HTTPStatus.BAD_REQUEST)
            return
        with get_db() as con:
            msg = con.execute(
                """
                SELECT
                    m.id, m.conversation_id, m.role, m.content, m.public_payload, m.admin_payload, m.created_at,
                    c.user_id, c.deleted_at AS conversation_deleted_at
                FROM messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = ? AND c.user_id = ? AND m.deleted_at IS NULL AND c.deleted_at IS NULL
                """,
                (message_id, user["id"]),
            ).fetchone()
            if msg is None:
                self.send_json({"error": "채팅을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
                return
            deleted_at = now_iso()
            snapshot = {"message": dict(msg)}
            con.execute(
                """
                INSERT INTO deletion_logs (target_type, target_id, user_id, snapshot_json, deleted_at)
                VALUES ('message', ?, ?, ?, ?)
                """,
                (message_id, user["id"], json.dumps(snapshot, ensure_ascii=False), deleted_at),
            )
            con.execute(
                "UPDATE messages SET deleted_at = ?, deleted_by = ? WHERE id = ?",
                (deleted_at, user["id"], message_id),
            )
            con.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (deleted_at, msg["conversation_id"]),
            )
        self.send_json({"ok": True, "deleted_id": message_id})

    def handle_get_scenario(self, user: dict[str, Any]) -> None:
        with get_db() as con:
            row = con.execute("SELECT id, overview, details, workers, updated_at FROM scenarios WHERE user_id = ?", (user["id"],)).fetchone()
            analysis = None
            if row:
                analysis = con.execute(
                    "SELECT status, analysis_json, model_name, error_message, updated_at FROM scenario_analyses WHERE scenario_id = ? AND user_id = ?",
                    (row["id"], user["id"]),
                ).fetchone()
        scenario_payload = dict(row) if row else {"overview": "", "details": "", "workers": "", "updated_at": ""}
        scenario_payload.pop("id", None)
        self.send_json({"scenario": scenario_payload, "analysis": self.scenario_analysis_payload(analysis)})

    def handle_save_scenario(self, user: dict[str, Any]) -> None:
        from rag.scenario_analysis import scenario_hash
        from rag.schemas import AccidentScenario

        data = self.read_json()
        overview = str(data.get("overview", ""))
        details = str(data.get("details", ""))
        workers = str(data.get("workers", ""))
        digest = scenario_hash(AccidentScenario(overview=overview, details=details, workers=workers))
        ts = now_iso()
        with get_db() as con:
            con.execute(
                """
                INSERT INTO scenarios (user_id, overview, details, workers, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    overview = excluded.overview,
                    details = excluded.details,
                    workers = excluded.workers,
                    updated_at = excluded.updated_at
                """,
                (user["id"], overview, details, workers, ts),
            )
            scenario_row = con.execute("SELECT id FROM scenarios WHERE user_id = ?", (user["id"],)).fetchone()
            analysis = con.execute(
                "SELECT status, analysis_json, model_name, error_message, updated_at, scenario_hash FROM scenario_analyses WHERE scenario_id = ?",
                (scenario_row["id"],),
            ).fetchone()
            if analysis is None:
                con.execute(
                    """
                    INSERT INTO scenario_analyses
                        (scenario_id, user_id, scenario_hash, status, created_at, updated_at)
                    VALUES (?, ?, ?, 'pending', ?, ?)
                    """,
                    (scenario_row["id"], user["id"], digest, ts, ts),
                )
            elif analysis["scenario_hash"] != digest:
                con.execute(
                    """
                    UPDATE scenario_analyses
                    SET scenario_hash = ?, status = 'pending', analysis_json = NULL,
                        raw_response = NULL, model_name = NULL, error_message = NULL, updated_at = ?
                    WHERE scenario_id = ? AND user_id = ?
                    """,
                    (digest, ts, scenario_row["id"], user["id"]),
                )
            analysis = con.execute(
                "SELECT status, analysis_json, model_name, error_message, updated_at FROM scenario_analyses WHERE scenario_id = ? AND user_id = ?",
                (scenario_row["id"], user["id"]),
            ).fetchone()
        self.send_json(
            {
                "scenario": {"overview": overview, "details": details, "workers": workers, "updated_at": ts},
                "analysis": self.scenario_analysis_payload(analysis),
            }
        )

    @staticmethod
    def scenario_analysis_payload(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            return {"status": "not_analyzed", "profile": None, "model_name": "", "error": "", "updated_at": ""}
        try:
            profile = json.loads(row["analysis_json"]) if row["analysis_json"] else None
        except (TypeError, json.JSONDecodeError):
            profile = None
        return {
            "status": row["status"],
            "profile": profile,
            "model_name": row["model_name"] or "",
            "error": row["error_message"] or "",
            "updated_at": row["updated_at"] or "",
        }

    def handle_analyze_scenario(self, user: dict[str, Any]) -> None:
        from rag.config import LLM_MODEL
        from rag.scenario_analysis import analyze_scenario, scenario_hash
        from rag.schemas import AccidentScenario

        with get_db() as con:
            row = con.execute(
                "SELECT id, overview, details, workers FROM scenarios WHERE user_id = ?",
                (user["id"],),
            ).fetchone()
            if row is None or not any(str(row[key]).strip() for key in ("overview", "details", "workers")):
                self.send_json({"error": "분석할 시나리오를 먼저 저장하세요."}, HTTPStatus.BAD_REQUEST)
                return
            scenario = AccidentScenario(overview=row["overview"], details=row["details"], workers=row["workers"])
            digest = scenario_hash(scenario)
            ts = now_iso()
            con.execute(
                """
                INSERT INTO scenario_analyses
                    (scenario_id, user_id, scenario_hash, status, created_at, updated_at)
                VALUES (?, ?, ?, 'analyzing', ?, ?)
                ON CONFLICT(scenario_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    scenario_hash = excluded.scenario_hash,
                    status = 'analyzing',
                    analysis_json = NULL,
                    raw_response = NULL,
                    model_name = NULL,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (row["id"], user["id"], digest, ts, ts),
            )

        started = time.time()
        try:
            profile, raw_response = analyze_scenario(scenario)
        except Exception as exc:
            failed_at = now_iso()
            with get_db() as con:
                con.execute(
                    """
                    UPDATE scenario_analyses
                    SET status = 'failed', error_message = ?, model_name = ?, updated_at = ?
                    WHERE scenario_id = ? AND user_id = ? AND scenario_hash = ?
                    """,
                    (str(exc), LLM_MODEL, failed_at, row["id"], user["id"], digest),
                )
            self.send_json({"error": user_facing_chat_error(exc)}, HTTPStatus.BAD_GATEWAY)
            return

        completed_at = now_iso()
        elapsed_ms = int((time.time() - started) * 1000)
        with get_db() as con:
            current = con.execute(
                "SELECT overview, details, workers FROM scenarios WHERE id = ? AND user_id = ?",
                (row["id"], user["id"]),
            ).fetchone()
            if current is None or scenario_hash(AccidentScenario(**dict(current))) != digest:
                self.send_json({"error": "분석 중 시나리오가 변경되었습니다. 다시 분석하세요."}, HTTPStatus.CONFLICT)
                return
            con.execute(
                """
                UPDATE scenario_analyses
                SET status = 'complete', analysis_json = ?, raw_response = ?, model_name = ?,
                    error_message = NULL, updated_at = ?
                WHERE scenario_id = ? AND user_id = ? AND scenario_hash = ?
                """,
                (json.dumps(profile, ensure_ascii=False), raw_response, LLM_MODEL, completed_at, row["id"], user["id"], digest),
            )
            analysis = con.execute(
                "SELECT status, analysis_json, model_name, error_message, updated_at FROM scenario_analyses WHERE scenario_id = ? AND user_id = ?",
                (row["id"], user["id"]),
            ).fetchone()
        self.send_json({"analysis": self.scenario_analysis_payload(analysis), "elapsed_ms": elapsed_ms})

    def handle_update_scenario_analysis(self, user: dict[str, Any]) -> None:
        from rag.scenario_analysis import normalize_user_scenario_profile, scenario_hash
        from rag.schemas import AccidentScenario

        data = self.read_json()
        submitted = data.get("profile")
        if not isinstance(submitted, dict):
            self.send_json({"error": "수정할 분석 정보를 입력하세요."}, HTTPStatus.BAD_REQUEST)
            return

        with get_db() as con:
            row = con.execute(
                """
                SELECT s.id, s.overview, s.details, s.workers,
                       a.scenario_hash, a.status, a.analysis_json
                FROM scenarios s
                JOIN scenario_analyses a ON a.scenario_id = s.id AND a.user_id = s.user_id
                WHERE s.user_id = ?
                """,
                (user["id"],),
            ).fetchone()
            if row is None or row["status"] != "complete" or not row["analysis_json"]:
                self.send_json({"error": "완료된 시나리오 분석이 없습니다."}, HTTPStatus.CONFLICT)
                return

            scenario = AccidentScenario(
                overview=row["overview"],
                details=row["details"],
                workers=row["workers"],
            )
            if scenario_hash(scenario) != row["scenario_hash"]:
                self.send_json({"error": "시나리오가 변경되었습니다. 다시 분석하세요."}, HTTPStatus.CONFLICT)
                return
            try:
                current = json.loads(row["analysis_json"])
                profile = normalize_user_scenario_profile(submitted, current)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            ts = now_iso()
            before_json = json.dumps(current, ensure_ascii=False)
            after_json = json.dumps(profile, ensure_ascii=False)
            con.execute(
                """
                INSERT INTO scenario_analysis_edits
                    (scenario_id, user_id, before_json, after_json, edited_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (row["id"], user["id"], before_json, after_json, ts),
            )
            con.execute(
                """
                UPDATE scenario_analyses
                SET analysis_json = ?, error_message = NULL, updated_at = ?
                WHERE scenario_id = ? AND user_id = ? AND scenario_hash = ?
                """,
                (after_json, ts, row["id"], user["id"], row["scenario_hash"]),
            )
            analysis = con.execute(
                """
                SELECT status, analysis_json, model_name, error_message, updated_at
                FROM scenario_analyses
                WHERE scenario_id = ? AND user_id = ?
                """,
                (row["id"], user["id"]),
            ).fetchone()
        self.send_json({"analysis": self.scenario_analysis_payload(analysis)})

    def handle_chat(self, user: dict[str, Any]) -> None:
        data = self.read_json()
        question = str(data.get("question", "")).strip()
        conversation_id = int(data.get("conversation_id") or 0)
        requested_mode = str(data.get("mode", "")).strip()
        if requested_mode not in {"scenario", "general"}:
            requested_mode = ""
        if not question:
            self.send_json({"error": "질문을 입력하세요."}, HTTPStatus.BAD_REQUEST)
            return

        with get_db() as con:
            conv = con.execute(
                "SELECT id, mode FROM conversations WHERE id = ? AND user_id = ? AND deleted_at IS NULL",
                (conversation_id, user["id"]),
            ).fetchone()
            if conv is None:
                ts = now_iso()
                mode = requested_mode or "scenario"
                cur = con.execute(
                    "INSERT INTO conversations (user_id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (user["id"], question[:40] or "새 상담", mode, ts, ts),
                )
                conversation_id = cur.lastrowid
            else:
                mode = str(conv["mode"] or "scenario")
            scenario_row = con.execute(
                "SELECT id, overview, details, workers FROM scenarios WHERE user_id = ?",
                (user["id"],),
            ).fetchone()
            analysis_row = None
            if scenario_row:
                analysis_row = con.execute(
                    """
                    SELECT scenario_hash, analysis_json
                    FROM scenario_analyses
                    WHERE scenario_id = ? AND user_id = ? AND status = 'complete'
                    """,
                    (scenario_row["id"], user["id"]),
                ).fetchone()

        try:
            from rag.citation_validator import validate_answer_citations
            from rag.chatbot import build_retrieval_query
            from rag.chatbot import rag_chat
            from rag.chatbot import reset_chat_runtime_state
            from rag.config import LLM_MODEL, LLM_PROVIDER
            from rag.question_graph import public_graph_trace, run_question_graph

            if LLM_PROVIDER == "anthropic":
                from rag.claude_chat import claude_rag_chat as rag_chat
            from rag.report_payload import build_report_pages
            from rag.schemas import AccidentScenario, ChatRequest, ChatResponse
        except Exception as exc:
            self.send_json(
                {
                    "error": (
                        "RAG 의존성을 불러오지 못했습니다. requirements.txt 설치 또는 CLI 실행 환경에서 "
                        f"서버를 실행하세요. 상세: {exc}"
                    )
                },
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        scenario = None
        scenario_profile = None
        if mode == "scenario" and scenario_row and any(scenario_row[key] for key in ("overview", "details", "workers")):
            scenario = AccidentScenario(
                overview=scenario_row["overview"],
                details=scenario_row["details"],
                workers=scenario_row["workers"],
            )
            if analysis_row:
                from rag.scenario_analysis import scenario_hash

                if analysis_row["scenario_hash"] == scenario_hash(scenario):
                    try:
                        scenario_profile = json.loads(analysis_row["analysis_json"])
                    except (TypeError, json.JSONDecodeError):
                        scenario_profile = None

        user_ts = now_iso()
        started = time.time()
        try:
            reset_chat_runtime_state(clear_scenario_value=True)
            retrieval_query = build_retrieval_query(question, scenario, scenario_profile)
            graph_state = run_question_graph(
                question,
                mode=mode,
                cache_context=retrieval_query,
                scenario_profile=scenario_profile,
            )
            response = rag_chat(
                ChatRequest(
                    question=question,
                    scenario=scenario,
                    scenario_profile=scenario_profile,
                    mode=mode,
                )
            )
        except Exception as exc:
            self.send_json({"error": user_facing_chat_error(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        assistant_ts = now_iso()
        elapsed_ms = int((time.time() - started) * 1000)
        citation_check = response.citation_check or validate_answer_citations(response.answer, response.sources)
        graph_trace = response.graph_trace or public_graph_trace(graph_state)
        public_payload = {
            "answer": response.answer,
            "mode": mode,
            "request_question": question,
            "sources": [source_to_public(source) for source in response.sources],
            "report_pages": build_report_pages(response.answer, response.sources) if mode == "scenario" else [],
        }
        admin_payload = {
            **public_payload,
            "sources": [source_to_admin(source) for source in response.sources],
            "model_name": LLM_MODEL,
            "mode": mode,
            "elapsed_ms": elapsed_ms,
            "citation_check": citation_check,
            "graph_trace": graph_trace,
            "cli_output": build_cli_output(
                response.answer,
                response.sources,
                elapsed_ms,
                LLM_MODEL,
                question,
                citation_check,
                graph_trace,
            ),
        }
        ts = now_iso()
        with get_db() as con:
            user_cur = con.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (conversation_id, question, user_ts),
            )
            cur = con.execute(
                """
                INSERT INTO messages (conversation_id, role, content, public_payload, admin_payload, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    response.answer,
                    json.dumps(public_payload, ensure_ascii=False),
                    json.dumps(admin_payload, ensure_ascii=False),
                    assistant_ts,
                ),
            )
            con.execute("UPDATE conversations SET updated_at = ?, title = CASE WHEN title = '새 상담' THEN ? ELSE title END WHERE id = ?", (assistant_ts, question[:40], conversation_id))
        message = {
            "id": cur.lastrowid,
            "role": "assistant",
            "content": response.answer,
            "payload": admin_payload if user["role"] == "admin" else public_payload,
            "created_at": assistant_ts,
        }
        user_message = {
            "id": user_cur.lastrowid,
            "role": "user",
            "content": question,
            "created_at": user_ts,
        }
        self.send_json({"conversation_id": conversation_id, "mode": mode, "user_message": user_message, "message": message})


class ASGIRequestAdapter(WebAppHandler):
    """Run the existing, tested request handlers behind an ASGI server."""

    def __init__(
        self,
        *,
        method: str,
        path: str,
        headers: Any,
        body: bytes,
        client_ip: str,
    ) -> None:
        self.command = method.upper()
        self.path = path
        self.headers = headers
        self.rfile = BytesIO(body)
        self.wfile = BytesIO()
        self.client_address = (client_ip, 0)
        self.response_status = int(HTTPStatus.OK)
        self.response_headers: list[tuple[str, str]] = []

    def send_response(self, code: int | HTTPStatus, message: str | None = None) -> None:
        self.response_status = int(code)

    def send_header(self, keyword: str, value: str) -> None:
        self.response_headers.append((keyword, value))

    def end_headers(self) -> None:
        return

    def send_error(
        self,
        code: int | HTTPStatus,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        self.send_json({"error": message or HTTPStatus(int(code)).phrase}, HTTPStatus(int(code)))

    def dispatch(self) -> None:
        handler = getattr(self, f"do_{self.command}", None)
        if handler is None:
            self.send_json({"error": "지원하지 않는 요청 방식입니다."}, HTTPStatus.METHOD_NOT_ALLOWED)
            return
        handler()


@asynccontextmanager
async def app_lifespan(_: FastAPI):
    init_db()
    with get_db() as con:
        con.execute("DELETE FROM sessions WHERE expires_at <= ?", (datetime.now(timezone.utc).isoformat(timespec="seconds"),))
    yield


app = FastAPI(
    title="건설현장 중대재해-산업안전 법령 상담 챗봇",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=app_lifespan,
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=list(dict.fromkeys([*(ALLOWED_HOSTS or ["localhost", "127.0.0.1"]), "testserver"])),
)


@app.middleware("http")
async def security_headers(request: Request, call_next: Any) -> Response:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return Response(
                    content=json_dumps({"error": "요청 데이터가 너무 큽니다."}),
                    status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    media_type="application/json",
                )
        except ValueError:
            return Response(
                content=json_dumps({"error": "잘못된 Content-Length 헤더입니다."}),
                status_code=HTTPStatus.BAD_REQUEST,
                media_type="application/json",
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
    )
    if SECURE_COOKIES:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.get("/healthz")
def healthz() -> dict[str, str]:
    with get_db() as con:
        con.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> Response:
    ready = STATIC_DIR.joinpath("index.html").is_file() and DB_PATH.parent.is_dir()
    return Response(
        content=json_dumps({"status": "ready" if ready else "not_ready"}),
        status_code=HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE,
        media_type="application/json",
    )


@app.api_route(
    "/{requested_path:path}",
    methods=["GET", "POST", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def asgi_dispatch(requested_path: str, request: Request) -> Response:
    body = await request.body()
    if len(body) > MAX_REQUEST_BYTES:
        return Response(
            content=json_dumps({"error": "요청 데이터가 너무 큽니다."}),
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            media_type="application/json",
        )

    path = "/" + requested_path
    if request.url.query:
        path = f"{path}?{request.url.query}"
    adapter = ASGIRequestAdapter(
        method=request.method,
        path=path,
        headers=request.headers,
        body=body,
        client_ip=request.client.host if request.client else "unknown",
    )

    if request.method in {"POST", "PATCH", "DELETE"} and request.url.path not in {"/api/login", "/api/register"}:
        user = adapter.current_user()
        supplied_csrf = request.headers.get("x-csrf-token", "")
        expected_csrf = str(user.get("_csrf_token", "")) if user else ""
        if user and (not supplied_csrf or not hmac.compare_digest(supplied_csrf, expected_csrf)):
            return Response(
                content=json_dumps({"error": "요청 보안 토큰이 유효하지 않습니다. 다시 로그인하세요."}),
                status_code=HTTPStatus.FORBIDDEN,
                media_type="application/json",
            )

    await run_in_threadpool(adapter.dispatch)
    response = Response(content=adapter.wfile.getvalue(), status_code=adapter.response_status)
    response.raw_headers = [
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in adapter.response_headers
    ]
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description="건설현장 중대재해-산업안전 법령 상담 챗봇 Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    args = parser.parse_args()
    import uvicorn

    init_db()
    print(f"건설현장 중대재해-산업안전 법령 상담 챗봇 Web UI: http://{args.host}:{args.port}")
    if ADMIN_CREATED:
        print(f"Initial admin username: {DEFAULT_ADMIN_USERNAME}")
        print(f"One-time initial admin password: {INITIAL_ADMIN_PASSWORD}")
        print("Set WEB_ADMIN_PASSWORD before first launch to choose the initial password.")
    uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=True)


if __name__ == "__main__":
    main()
