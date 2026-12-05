from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
USERS_PATH: Final[Path] = ROOT / "data" / "auth" / "users.json"
ROLES: Final = ("admin", "user")

SESSION_COOKIE: Final = "reuters_ir_session"
SESSION_TTL: Final = 8 * 60 * 60
COOKIE_SECURE: Final = (
    os.environ.get("REUTERS_IR_COOKIE_SECURE", "1") != "0"
)

_SCRYPT_N: Final = 2**14
_SCRYPT_R: Final = 8
_SCRYPT_P: Final = 1
_SCRYPT_DKLEN: Final = 32

RATE_LIMIT: Final = 5
RATE_WINDOW: Final = 60.0

_SECRET = os.environ.get("REUTERS_IR_SECRET")
if not _SECRET or len(_SECRET) < 32:
    raise RuntimeError(
        "REUTERS_IR_SECRET must be set to at least 32 characters. "
        "Set this environment variable before starting the application, "
        "for example: export REUTERS_IR_SECRET=\"$(python -c "
        "'import secrets; print(secrets.token_urlsafe(32))')\"."
    )
SECRET: Final = _SECRET

_USERS_LOCK = threading.RLock()
_SESSIONS_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_SESSIONS: dict[str, dict] = {}
_FAILURES: dict[str, list[float]] = {}
_ADDRESS_FAILURES: dict[str, list[float]] = {}

# The cache key is (mtime_ns, size). A missing file is cached under None.
_USERS_CACHE: tuple[tuple[int, int] | None, dict] | None = None

_DUMMY_SALT = b"\x00" * 16
_DUMMY_HASH = (
    f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_DUMMY_SALT.hex()}$"
    + hashlib.scrypt(
        b"dummy-password-value",
        salt=_DUMMY_SALT,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    ).hex()
)


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a fresh 16-byte salt."""
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Password must be at least 12 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return (
        f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$"
        f"{salt.hex()}${digest.hex()}"
    )


def verify_password(password: str, stored: str) -> bool:
    """Verify a password against a stored scrypt value; never raise."""
    try:
        parts = stored.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        if len(expected) != _SCRYPT_DKLEN:
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


def _users_file_key() -> tuple[int, int] | None:
    try:
        stat = USERS_PATH.stat()
    except FileNotFoundError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def invalidate_users_cache() -> None:
    """Drop the cached user store. Intended for tests and file watchers."""
    global _USERS_CACHE
    with _USERS_LOCK:
        _USERS_CACHE = None


def load_users(*, use_cache: bool = True) -> dict:
    """Load the user store, caching it by (mtime_ns, size).

    A missing file means no users and is cached under the ``None`` key.
    """
    global _USERS_CACHE
    with _USERS_LOCK:
        key = _users_file_key()
        if use_cache and _USERS_CACHE is not None and _USERS_CACHE[0] == key:
            return _USERS_CACHE[1]

        try:
            raw = USERS_PATH.read_text(encoding="utf-8")
        except FileNotFoundError:
            data: dict = {}
        else:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("The user file is invalid.")
            data = parsed

        _USERS_CACHE = (key, data)
        return data


def save_users(users: dict) -> None:
    """Write the user store atomically to disk and refresh the cache."""
    global _USERS_CACHE
    with _USERS_LOCK:
        USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = USERS_PATH.with_name(
            f".{USERS_PATH.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        )
        try:
            temp.write_text(
                json.dumps(users, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            try:
                os.chmod(temp, 0o600)
            except OSError:
                pass
            os.replace(temp, USERS_PATH)
            _USERS_CACHE = (_users_file_key(), users)
        finally:
            temp.unlink(missing_ok=True)


def _validate_username(username: str) -> None:
    if not isinstance(username, str) or not 3 <= len(username) <= 32:
        raise ValueError("Username must be between 3 and 32 characters.")
    if not all(
        c.isascii() and (c.isalnum() or c in "._-") for c in username
    ):
        raise ValueError(
            "Username may contain only letters, digits, dots, dashes, "
            "and underscores."
        )


def _session_version(entry: dict) -> int:
    value = entry.get("session_version", 0)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _is_active(entry: object) -> bool:
    return (
        isinstance(entry, dict)
        and not entry.get("deleted", False)
        and not entry.get("disabled", False)
        and entry.get("role") in ROLES
    )


def _purge_user_sessions(username: str) -> None:
    with _SESSIONS_LOCK:
        tokens = [
            token
            for token, session in _SESSIONS.items()
            if session.get("username") == username
        ]
        for token in tokens:
            _SESSIONS.pop(token, None)


def create_user(username: str, password: str, role: str) -> None:
    """Create a user, raising ValueError for invalid input or duplicates.

    A deleted username may be reused; the new record gets a fresh session
    version so tokens issued to the old account cannot be replayed.
    """
    _validate_username(username)
    if role not in ROLES:
        raise ValueError("Role must be 'admin' or 'user'.")
    with _USERS_LOCK:
        users = load_users(use_cache=False)
        existing = users.get(username)
        if isinstance(existing, dict) and not existing.get("deleted", False):
            raise ValueError("Username already exists.")
        previous = _session_version(existing) if isinstance(existing, dict) else 0
        users[username] = {
            "role": role,
            "password_hash": hash_password(password),
            "session_version": previous + 1,
            "disabled": False,
            "deleted": False,
        }
        save_users(users)


def authenticate(username: str, password: str) -> str | None:
    """Return the role for valid credentials, otherwise None."""
    users = load_users()
    entry = users.get(username)
    if isinstance(entry, dict) and isinstance(entry.get("password_hash"), str):
        stored = entry["password_hash"]
    else:
        stored = _DUMMY_HASH

    valid = verify_password(password, stored)
    if not _is_active(entry) or not valid:
        return None
    return entry["role"]


def _update_user(username: str, update, *, bump: bool = True) -> dict:
    with _USERS_LOCK:
        users = load_users(use_cache=False)
        entry = users.get(username)
        if not _is_active(entry):
            raise KeyError(username)
        update(entry)
        if bump:
            entry["session_version"] = _session_version(entry) + 1
        save_users(users)
        updated = dict(entry)
    if bump:
        _purge_user_sessions(username)
    return updated


def set_password(username: str, password: str) -> None:
    """Set a user's password and invalidate every existing session."""
    password_hash = hash_password(password)

    def update(entry: dict) -> None:
        entry["password_hash"] = password_hash

    _update_user(username, update)


def set_role(username: str, role: str, *, revoke_sessions: bool = False) -> None:
    """Change a user's role; the new role applies to existing sessions.

    By default, changing a role does not invalidate sessions: authorization is
    re-read from the store on every request, so a promotion applies immediately
    and a demotion returns 403. Pass ``revoke_sessions=True`` to force a
    re-login as well.
    """
    if role not in ROLES:
        raise ValueError("Role must be 'admin' or 'user'.")

    def update(entry: dict) -> None:
        entry["role"] = role

    _update_user(username, update, bump=revoke_sessions)


def disable_user(username: str) -> None:
    """Disable a user and invalidate every existing session."""

    def update(entry: dict) -> None:
        entry["disabled"] = True

    _update_user(username, update)


def enable_user(username: str) -> None:
    """Enable a user and invalidate every existing session."""

    def update(entry: dict) -> None:
        entry["disabled"] = False

    _update_user(username, update)


def logout_everywhere(username: str) -> None:
    """Invalidate every session for a user without changing credentials."""

    def update(entry: dict) -> None:
        return None

    _update_user(username, update)


def delete_user(username: str) -> None:
    """Delete a user, keeping a tombstone that revokes all old sessions."""
    with _USERS_LOCK:
        users = load_users(use_cache=False)
        entry = users.get(username)
        if not isinstance(entry, dict) or entry.get("deleted", False):
            raise KeyError(username)
        users[username] = {
            "role": "user",
            "session_version": _session_version(entry) + 1,
            "disabled": True,
            "deleted": True,
        }
        save_users(users)
    _purge_user_sessions(username)


def _sign(token: str) -> str:
    return hmac.new(
        SECRET.encode("utf-8"), token.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def create_session(username: str) -> str | None:
    """Create an absolute-expiry session for an active user."""
    users = load_users()
    entry = users.get(username)
    if not _is_active(entry):
        return None
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _SESSIONS_LOCK:
        _SESSIONS[token] = {
            "username": username,
            "session_version": _session_version(entry),
            "expires": now + SESSION_TTL,
        }
    return f"{token}.{_sign(token)}"


def _token_from_cookie(cookie_value: str | None) -> str | None:
    """Verify the signature in constant time, then return the token."""
    if not isinstance(cookie_value, str):
        return None
    parts = cookie_value.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    token, signature = parts
    if not hmac.compare_digest(_sign(token), signature):
        return None
    return token


def get_session(cookie_value: str | None) -> dict | None:
    """Return the current user for a valid session, or None.

    The role and session version come from the user store on every call. The
    absolute expiry is set at login and is never extended here.
    """
    token = _token_from_cookie(cookie_value)
    if token is None:
        return None

    now = time.time()
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(token)
        if session is None:
            return None
        if session["expires"] <= now:
            _SESSIONS.pop(token, None)
            return None
        username = session["username"]
        version = session["session_version"]
        expires = session["expires"]

    entry = load_users().get(username)
    if (
        not _is_active(entry)
        or _session_version(entry) != version
    ):
        with _SESSIONS_LOCK:
            _SESSIONS.pop(token, None)
        return None

    return {
        "username": username,
        "role": entry["role"],
        "session_version": version,
        "expires": expires,
    }


def destroy_session(cookie_value: str | None) -> None:
    token = _token_from_cookie(cookie_value)
    if token is None:
        return
    with _SESSIONS_LOCK:
        _SESSIONS.pop(token, None)


def _recent_failures(
    failures: dict[str, list[float]], key: str, now: float
) -> list[float]:
    attempts = [t for t in failures.get(key, ()) if now - t < RATE_WINDOW]
    if attempts:
        failures[key] = attempts
    else:
        failures.pop(key, None)
    return attempts


def _prune_failures(failures: dict[str, list[float]], now: float) -> None:
    """Drop keys whose whole window has expired so the dict stays bounded."""
    expired = [
        key
        for key, attempts in failures.items()
        if not any(now - t < RATE_WINDOW for t in attempts)
    ]
    for key in expired:
        failures.pop(key, None)


def is_rate_limited(username: str, address: str) -> bool:
    """Return True when the username or the client address is locked out."""
    now = time.time()
    with _RATE_LOCK:
        _prune_failures(_FAILURES, now)
        _prune_failures(_ADDRESS_FAILURES, now)
        return (
            len(_recent_failures(_FAILURES, username, now)) >= RATE_LIMIT
            or len(_recent_failures(_ADDRESS_FAILURES, address, now))
            >= RATE_LIMIT
        )


def record_failure(username: str, address: str) -> None:
    """Record one failed login against both the username and the address."""
    now = time.time()
    with _RATE_LOCK:
        _prune_failures(_FAILURES, now)
        _prune_failures(_ADDRESS_FAILURES, now)
        attempts = _recent_failures(_FAILURES, username, now)
        attempts.append(now)
        _FAILURES[username] = attempts
        attempts = _recent_failures(_ADDRESS_FAILURES, address, now)
        attempts.append(now)
        _ADDRESS_FAILURES[address] = attempts


def clear_failures(username: str, address: str) -> None:
    """Forget the failures for a username and an address after a success."""
    with _RATE_LOCK:
        _FAILURES.pop(username, None)
        _ADDRESS_FAILURES.pop(address, None)


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Reuters IR users.")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create-user", help="Create a user.")
    create.add_argument("username")
    create.add_argument("--role", required=True, choices=ROLES)

    role = sub.add_parser("set-role", help="Change a user's role.")
    role.add_argument("username")
    role.add_argument("--role", required=True, choices=ROLES)

    password = sub.add_parser("set-password", help="Change a user's password.")
    password.add_argument("username")

    for name, help_text in (
        ("disable-user", "Disable a user."),
        ("enable-user", "Enable a user."),
        ("delete-user", "Delete a user."),
        ("logout-everywhere", "Invalidate every session for a user."),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("username")

    sub.add_parser("list-users", help="List users.")

    args = parser.parse_args(argv)

    try:
        if args.command == "create-user":
            password = getpass.getpass("Password: ")
            confirmation = getpass.getpass("Confirm password: ")
            if password != confirmation:
                raise ValueError("Passwords do not match.")
            create_user(args.username, password, args.role)
            print(
                f'User "{args.username}" created with role "{args.role}".'
            )
            return 0

        if args.command == "set-role":
            set_role(args.username, args.role)
            print(f'Role for "{args.username}" set to "{args.role}".')
            return 0

        if args.command == "set-password":
            password = getpass.getpass("Password: ")
            confirmation = getpass.getpass("Confirm password: ")
            if password != confirmation:
                raise ValueError("Passwords do not match.")
            set_password(args.username, password)
            print(f'Password for "{args.username}" changed.')
            return 0

        if args.command == "disable-user":
            disable_user(args.username)
            print(f'User "{args.username}" disabled.')
            return 0

        if args.command == "enable-user":
            enable_user(args.username)
            print(f'User "{args.username}" enabled.')
            return 0

        if args.command == "delete-user":
            delete_user(args.username)
            print(f'User "{args.username}" deleted.')
            return 0

        if args.command == "logout-everywhere":
            logout_everywhere(args.username)
            print(f'All sessions for "{args.username}" invalidated.')
            return 0

        users = load_users()
        if not users:
            print("No users found.")
            return 0
        for username in sorted(users):
            entry = users[username]
            if not isinstance(entry, dict) or entry.get("deleted", False):
                continue
            role = entry.get("role", "?")
            print(f"{username}\t{role}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
