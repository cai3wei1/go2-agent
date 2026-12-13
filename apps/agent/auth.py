"""
auth.py -- accounts and bearer tokens, deliberately minimal.

Scope, as specified by the user:

  * Simple username + password accounts.
  * **Passwords are stored in plaintext, for now.** This is recorded prominently
    below and not hidden, because a file full of plaintext passwords is a fact
    about the system that whoever runs it needs to know.
  * **Anonymous users can still operate the robot.** Requiring a login to drive
    would be a worse product for a single-operator robot, and the user explicitly
    asked for it not to work that way. What anonymity costs is *persistence*: an
    anonymous session is not written to disk.

The security property that is NOT compromised: the server never trusts a
client-supplied identity. Before this change the caller passed a bare
`session_id` string, so anyone could read or overwrite anyone else's session by
guessing it. Now an identity comes from a token the server issued, and the
workspace is resolved from that token -- the client cannot name someone else's
workspace at all.

Token storage hashes the token before writing it, so a leaked `auth.json` does not
hand over live sessions. That costs nothing and is a different trade-off from the
password decision.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Optional

log = logging.getLogger("go2.agent.auth")

# ---------------------------------------------------------------------------
# !! PLAINTEXT PASSWORDS !!
#
# Requested explicitly by the user, and honoured. The consequences, so nobody has
# to rediscover them:
#
#   * anyone who can read auth.json knows every password
#   * people reuse passwords, so this can expose accounts elsewhere
#   * the file must not be committed, backed up to a shared location, or served
#
# The migration path is in `_hash` and `verify_password`: switching to a real KDF
# is a change to those two functions plus a one-time rehash on next login, because
# the stored record already carries a `scheme` field for exactly that.
# ---------------------------------------------------------------------------
PLAINTEXT_WARNING = (
    "密码以明文存储（按用户要求）。auth.json 一旦泄漏等于所有密码泄漏，"
    "不要提交到版本库、不要放进共享备份。"
)

DEFAULT_ADMIN = "admin"
DEFAULT_ADMIN_PASSWORD = "admin"

TOKEN_TTL_S = 30 * 24 * 3600      # 30 days
SCHEME = "plaintext"


@dataclass
class User:
    username: str
    password: str = ""
    scheme: str = SCHEME
    role: str = "operator"
    created_at: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        """Everything except the password. Used for every API response."""
        return {"username": self.username, "role": self.role,
                "created_at": self.created_at}


@dataclass
class Identity:
    """Who is making a request, and where their data lives.

    `workspace_id` is None for anonymous callers, which is what makes the
    difference between "usable but ephemeral" and "persisted". It is resolved
    server-side from the token, never taken from the request body.
    """

    username: Optional[str] = None
    role: str = "anonymous"
    workspace_id: Optional[str] = None
    token: Optional[str] = None

    @property
    def authenticated(self) -> bool:
        return self.username is not None

    @property
    def persistent(self) -> bool:
        return self.workspace_id is not None

    def public(self) -> dict[str, Any]:
        return {
            "authenticated": self.authenticated,
            "username": self.username,
            "role": self.role,
            "workspace": self.workspace_id,
            "persistent": self.persistent,
        }


ANONYMOUS = Identity()


def _hash(password: str) -> str:
    """Placeholder for a real KDF.

    Chosen so the migration is mechanical: when this becomes bcrypt/argon2, set
    `scheme` to the new name and verify_password dispatches on it. Existing
    plaintext rows can be rehashed on the next successful login without locking
    anyone out.
    """
    return password


def verify_password(stored: str, supplied: str, scheme: str = SCHEME) -> bool:
    if scheme == SCHEME:
        # compare_digest keeps the comparison constant-time even in the plaintext
        # case; it is free and removes one class of timing leak.
        return hmac.compare_digest(stored, supplied)
    raise ValueError(f"unknown password scheme {scheme!r}")


class AuthStore:
    """Accounts plus issued tokens, in one JSON file.

    Single file, single lock: this serves one robot and a handful of people. A
    database would be more machinery than the problem needs.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()
        self._users: dict[str, User] = {}
        self._tokens: dict[str, dict[str, Any]] = {}   # hash -> {username, expires}
        self.load()

    # -- persistence --------------------------------------------------------

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.error("could not read %s: %s -- starting with no accounts",
                      self.path, exc)
            return
        for name, rec in (raw.get("users") or {}).items():
            self._users[name] = User(
                username=name,
                password=rec.get("password", ""),
                scheme=rec.get("scheme", SCHEME),
                role=rec.get("role", "operator"),
                created_at=rec.get("created_at", time.time()),
            )
        self._tokens = dict(raw.get("tokens") or {})
        log.info("auth: loaded %d account(s) from %s", len(self._users), self.path)

    def save(self) -> None:
        with self._lock:
            payload = {
                "warning": PLAINTEXT_WARNING,
                "users": {
                    u.username: {
                        "password": u.password,
                        "scheme": u.scheme,
                        "role": u.role,
                        "created_at": u.created_at,
                    } for u in self._users.values()
                },
                "tokens": self._tokens,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass      # best effort; Windows may not honour it

    # -- accounts -----------------------------------------------------------

    def ensure_default_admin(self) -> bool:
        """Create an initial admin so the system is reachable on first run.

        Without this there is no way in: every account would have to be added by
        editing JSON by hand.
        """
        with self._lock:
            if self._users:
                return False
            self._users[DEFAULT_ADMIN] = User(
                username=DEFAULT_ADMIN,
                password=_hash(DEFAULT_ADMIN_PASSWORD),
                role="admin",
            )
            self.save()
        log.warning("auth: created the default account %s / %s -- change it",
                    DEFAULT_ADMIN, DEFAULT_ADMIN_PASSWORD)
        return True

    def has_any_user(self) -> bool:
        return bool(self._users)

    def list_users(self) -> list[dict[str, Any]]:
        return [u.public() for u in sorted(self._users.values(),
                                           key=lambda u: u.username)]

    def create_user(self, username: str, password: str,
                    role: str = "operator") -> User:
        username = username.strip()
        if not username:
            raise ValueError("用户名不能为空")
        if not password:
            raise ValueError("密码不能为空")
        with self._lock:
            if username in self._users:
                raise ValueError(f"用户 {username} 已存在")
            user = User(username=username, password=_hash(password), role=role)
            self._users[username] = user
            self.save()
        log.info("auth: created user %r (role=%s)", username, role)
        return user

    def delete_user(self, username: str) -> bool:
        with self._lock:
            if username not in self._users:
                return False
            self._users.pop(username)
            for h in [h for h, t in self._tokens.items()
                      if t.get("username") == username]:
                self._tokens.pop(h, None)
            self.save()
        log.info("auth: deleted user %r", username)
        return True

    def set_password(self, username: str, password: str) -> bool:
        with self._lock:
            user = self._users.get(username)
            if user is None:
                return False
            user.password = _hash(password)
            user.scheme = SCHEME
            self._tokens = {h: t for h, t in self._tokens.items()
                            if t.get("username") != username}
            self.save()
        return True

    # -- sessions -----------------------------------------------------------

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def login(self, username: str, password: str) -> Optional[str]:
        with self._lock:
            user = self._users.get(username.strip())
            if user is None or not verify_password(user.password, password,
                                                   user.scheme):
                return None
            token = secrets.token_urlsafe(32)
            self._tokens[self._token_hash(token)] = {
                "username": user.username,
                "expires": time.time() + TOKEN_TTL_S,
            }
            self.save()
        return token

    def logout(self, token: str) -> bool:
        with self._lock:
            removed = self._tokens.pop(self._token_hash(token), None)
            if removed:
                self.save()
            return removed is not None

    def identity_for(self, token: Optional[str]) -> Identity:
        """Resolve a token to an identity. Unknown or expired -> anonymous.

        Deliberately never raises: an unauthenticated request is a supported
        state, not an error.
        """
        if not token:
            return Identity()
        with self._lock:
            h = self._token_hash(token)
            rec = self._tokens.get(h)
            if rec is None:
                return Identity()
            if rec.get("expires", 0) < time.time():
                self._tokens.pop(h, None)
                self.save()
                return Identity()
            username = rec.get("username")
            user = self._users.get(username)
            if user is None:
                return Identity()
            return Identity(username=user.username, role=user.role,
                            workspace_id=user.username, token=token)

    def purge_expired(self) -> int:
        with self._lock:
            now = time.time()
            dead = [h for h, t in self._tokens.items()
                    if t.get("expires", 0) < now]
            for h in dead:
                self._tokens.pop(h, None)
            if dead:
                self.save()
        return len(dead)
