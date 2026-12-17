"""
Research Assistant AI — Streamlit UI
Communicates with FastAPI backend at API_BASE_URL.
Auth via Supabase (anon key, client-side only).
"""

import streamlit as st
import requests
import json
import os
import html
import base64
import hashlib
import secrets
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl
from dotenv import load_dotenv

load_dotenv()
from typing import Optional, Dict, Any
from datetime import datetime
import logging
from oauth_pkce_store import STATE_PATTERN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Research Assistant AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _runtime_setting(name: str, default: str = "") -> str:
    """Read deployment settings from environment variables or Streamlit secrets."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return str(value).strip()


from cryptography.fernet import Fernet, InvalidToken

# ── Cookie Manager ────────────────────────────────────────────────────────
# Instantiate once at script scope. If the browser component is unavailable,
# the app continues with Streamlit session state (persistence lasts for the tab).
COOKIE_SECRET = _runtime_setting("COOKIE_SECRET")
COOKIE_PREFIX = "research_assistant_"
_cookie_manager = None
_cookie_init_error = None
try:
    import extra_streamlit_components as stx

    _cookie_manager = stx.CookieManager(key="research_assistant_cookie_manager")
except Exception as exc:
    _cookie_init_error = exc
    logger.exception("Cookie component unavailable; %s: %s", type(exc).__name__, exc)


class CookieStore:
    """Keep cookie values encrypted in the browser; fall back to session state."""

    def __init__(self, manager, password: str, prefix: str):
        self.manager = manager
        self.prefix = prefix
        self._write_index = 0
        self.fernet = None
        if password:
            key = base64.urlsafe_b64encode(hashlib.sha256(password.encode("utf-8")).digest())
            self.fernet = Fernet(key)
        if not self.fernet:
            self.manager = None
            logger.warning("COOKIE_SECRET is unset; using session-only auth state")

    @staticmethod
    def _state_key(name: str) -> str:
        return f"_auth_cookie_{name}"

    def get(self, name: str, default: str = "") -> str:
        if self.manager and self.fernet:
            try:
                encrypted = self.manager.get(f"{self.prefix}{name}")
                if encrypted:
                    return self.fernet.decrypt(encrypted.encode("ascii")).decode("utf-8")
            except InvalidToken:
                logger.info("Ignoring an invalid or expired auth cookie: %s", name)
            except Exception as exc:
                logger.warning("Cookie read failed; using session state: %s", exc)
                self.manager = None
        return st.session_state.get(self._state_key(name), default)

    def __setitem__(self, name: str, value: str) -> None:
        value = value or ""
        st.session_state[self._state_key(name)] = value
        if not self.manager or not self.fernet:
            return
        try:
            self._write_index += 1
            encrypted = self.fernet.encrypt(value.encode("utf-8")).decode("ascii")
            secure_cookie = (
                bool(os.getenv("RENDER_EXTERNAL_URL"))
                or "streamlit.app" in _runtime_setting("OAUTH_REDIRECT_URL")
            )
            self.manager.set(
                f"{self.prefix}{name}",
                encrypted,
                key=f"research_assistant_cookie_set_{self._write_index}",
                max_age=60 * 60 * 24 * 30,
                secure=secure_cookie,
                same_site="lax",
            )
        except Exception as exc:
            logger.warning("Cookie write failed; using session state: %s", exc)
            self.manager = None

    def save(self) -> None:
        # extra-streamlit-components emits cookie updates when set() is called.
        return


cookies = CookieStore(_cookie_manager, COOKIE_SECRET, COOKIE_PREFIX)
if _cookie_init_error:
    st.warning(
        "Browser cookie storage is unavailable. The app will still work, but "
        "signing in may not persist after this tab is closed."
    )
elif not cookies.manager:
    st.warning(
        "COOKIE_SECRET is not set. The app will still work, but signing in may "
        "not persist after this tab is closed."
    )

API_HOSTPORT = os.getenv("API_HOSTPORT", "")
API_BASE_URL = os.getenv("API_BASE_URL") or (
    f"http://{API_HOSTPORT}" if API_HOSTPORT else "http://localhost:8000"
)
API_TIMEOUT = 300

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_CONFIGURED = bool(SUPABASE_URL and SUPABASE_ANON_KEY)


st.markdown("""
<style>
    .main { padding-top: 1rem; }

    /* Kill red border and Press Enter tooltip on password/text inputs */
    div[data-baseweb="input"] {
        border-color: #3a3a3a !important;
        box-shadow: none !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #555 !important;
        box-shadow: none !important;
    }
    [data-testid="InputInstructions"],
    div[data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Replace Streamlit's default red primary button with professional blue */
    .stButton > button[kind="primary"] {
        background-color: #2563eb !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
    }
    .stAlert {
        background-color: #0f172a !important;
        border-left: 4px solid #2563eb !important;
        color: #e2e8f0 !important;
    }
    .stAlert p,
    .stAlert div,
    .stAlert span,
    .stAlert li {
        color: #e2e8f0 !important;
    }
    .stAlert a {
        color: #93c5fd !important;
    }
    .stCaption {
        color: #94a3b8 !important;
    }

    /* Custom answer card for synthesis results */
    .answer-card {
        background: #f8fafc !important;
        border: 1px solid #d1d5db !important;
        border-radius: 18px !important;
        color: #111827 !important;
        padding: 1.1rem 1.2rem !important;
        margin: 0.75rem 0 !important;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.08) !important;
        line-height: 1.75 !important;
    }
    .answer-card p,
    .answer-card li,
    .answer-card span,
    .answer-card div {
        color: #111827 !important;
    }
    .answer-card a {
        color: #2563eb !important;
        text-decoration: none !important;
    }
    .answer-card a:hover {
        text-decoration: underline !important;
    }
    .answer-chip {
        display: inline-block !important;
        background: #e0f2fe !important;
        color: #1d4ed8 !important;
        border-radius: 999px !important;
        padding: 0.18rem 0.7rem !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        margin-bottom: 0.75rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────────────────────────────────

def init_session_state():
    defaults = {
        # auth
        "is_authenticated": False,
        "access_token": None,
        "refresh_token": None,
        "user_email": None,
        # research workflow
        "api_session_id": None,
        "vector_store_ready": False,
        "documents_info": {},
        "last_answer": None,
        "api_healthy": None,
        "api_checked_at": None,
        "active_tab": 0,
        "selected_question": "",
        "ask_inner_tab": 0,
        "suggestions": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


class SupabaseAuthError(Exception):
    """Readable error returned by Supabase Auth endpoints."""


def _supabase_auth_request(method: str, endpoint: str, *, payload=None, params=None, token=None):
    if not SUPABASE_CONFIGURED:
        raise SupabaseAuthError("Set SUPABASE_URL and SUPABASE_ANON_KEY to enable sign-in.")

    headers = {"apikey": SUPABASE_ANON_KEY, "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.request(
        method,
        f"{SUPABASE_URL.rstrip('/')}/auth/v1/{endpoint.lstrip('/')}",
        headers=headers,
        params=params,
        json=payload,
        timeout=20,
    )
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not response.ok:
        message = (
            data.get("msg") or data.get("message") or data.get("error_description")
            or data.get("error") or f"Supabase Auth returned HTTP {response.status_code}"
        )
        raise SupabaseAuthError(str(message))
    return data


def _save_auth_session(session: Dict[str, Any], user: Optional[Dict[str, Any]] = None):
    access_token = session.get("access_token")
    refresh_token = session.get("refresh_token")
    user = user or session.get("user") or {}
    if not access_token:
        raise SupabaseAuthError("Supabase did not return an access token.")

    email = user.get("email") or st.session_state.get("user_email") or ""
    st.session_state.is_authenticated = True
    st.session_state.access_token = access_token
    st.session_state.refresh_token = refresh_token
    st.session_state.user_email = email
    cookies["access_token"] = access_token
    cookies["refresh_token"] = refresh_token or ""
    cookies["user_email"] = email
    cookies.save()


def _clear_auth_cookies():
    for name in ("access_token", "refresh_token", "user_email"):
        cookies[name] = ""
    cookies.save()


def _token_expiry(token: str) -> Optional[int]:
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return int(json.loads(base64.urlsafe_b64decode(payload)).get("exp"))
    except (IndexError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _refresh_auth_session(refresh_token: str) -> Dict[str, Any]:
    return _supabase_auth_request(
        "POST", "token", params={"grant_type": "refresh_token"},
        payload={"refresh_token": refresh_token},
    )


def restore_from_cookies():
    """Restore or refresh the Supabase session stored for this browser."""
    if st.session_state.get("is_authenticated"):
        token = st.session_state.get("access_token") or ""
        expiry = _token_expiry(token) if token else None
        if expiry and expiry > int(datetime.now().timestamp()) + 60:
            return

    token = cookies.get("access_token", "")
    refresh_token = cookies.get("refresh_token", "")
    email = cookies.get("user_email", "")
    if not token and not refresh_token:
        return

    try:
        expiry = _token_expiry(token) if token else None
        active_refresh_token = refresh_token
        if not token or (expiry and expiry <= int(datetime.now().timestamp()) + 60):
            if not refresh_token:
                raise SupabaseAuthError("Your session expired. Please sign in again.")
            refreshed = _refresh_auth_session(refresh_token)
            _save_auth_session(refreshed)
            token = refreshed["access_token"]
            active_refresh_token = refreshed.get("refresh_token") or refresh_token
            email = (refreshed.get("user") or {}).get("email") or email

        user = _supabase_auth_request("GET", "user", token=token)
        _save_auth_session({"access_token": token, "refresh_token": active_refresh_token}, user=user)
        st.session_state.user_email = email or user.get("email", "")
        cookies["user_email"] = st.session_state.user_email
        cookies.save()
    except Exception as exc:
        logger.info("Clearing invalid Supabase session: %s", exc)
        _clear_auth_cookies()
        st.session_state.is_authenticated = False
        st.session_state.access_token = None
        st.session_state.refresh_token = None
        st.session_state.user_email = None


def _oauth_redirect_url() -> str:
    configured = _runtime_setting("OAUTH_REDIRECT_URL")
    if configured:
        return configured
    render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    return f"{render_url}/" if render_url else "http://localhost:8501/"


def _google_oauth_url() -> str:
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("ascii")).digest()
    ).decode("ascii").rstrip("=")
    state_api_key = _runtime_setting("OAUTH_STATE_API_KEY")
    if not state_api_key:
        raise RuntimeError("OAuth state storage is not configured on the UI")
    response = requests.post(
        f"{API_BASE_URL.rstrip('/')}/oauth/pkce/start",
        headers={"X-OAuth-State-Key": state_api_key},
        json={"state": state, "code_verifier": verifier},
        timeout=15,
    )
    if response.status_code != 204:
        raise RuntimeError("Could not prepare a secure Google sign-in session")
    callback = urlsplit(_oauth_redirect_url())
    callback_query = [
        (key, value) for key, value in parse_qsl(callback.query, keep_blank_values=True)
        if key != "state"
    ]
    callback_query.append(("state", state))
    query = urlencode({
        "provider": "google",
        "redirect_to": urlunsplit((
            callback.scheme, callback.netloc, callback.path,
            urlencode(callback_query), callback.fragment,
        )),
        "code_challenge": challenge,
        "code_challenge_method": "s256",
    })
    return f"{SUPABASE_URL.rstrip('/')}/auth/v1/authorize?{query}"


def handle_oauth_callback():
    """Exchange a Supabase PKCE callback code and restore the user session."""
    error = st.query_params.get("error_description") or st.query_params.get("error")
    code = st.query_params.get("code")
    state = st.query_params.get("state")
    if error:
        st.query_params.clear()
        st.error("Google sign-in failed. Please try again.")
        return
    if not code:
        return

    if not isinstance(state, str) or not STATE_PATTERN.fullmatch(state):
        st.query_params.clear()
        st.error("Sign-in session expired, please try again")
        if st.button("Try Google sign-in again", key="oauth_retry_missing_state"):
            st.rerun()
        return

    try:
        state_api_key = _runtime_setting("OAUTH_STATE_API_KEY")
        if not state_api_key:
            raise RuntimeError("OAuth state storage is not configured")
        state_response = requests.post(
            f"{API_BASE_URL.rstrip('/')}/oauth/pkce/consume",
            headers={"X-OAuth-State-Key": state_api_key},
            json={"state": state},
            timeout=15,
        )
        if state_response.status_code in (400, 410):
            st.query_params.clear()
            st.error("Sign-in session expired, please try again")
            if st.button("Try Google sign-in again", key="oauth_retry_expired_state"):
                st.rerun()
            return
        if not state_response.ok:
            raise RuntimeError("Could not retrieve the secure sign-in session")
        verifier = state_response.json().get("code_verifier")
        if not isinstance(verifier, str):
            raise RuntimeError("Could not retrieve the secure sign-in session")
        with st.spinner("Completing Google sign-in..."):
            session = _supabase_auth_request(
                "POST", "token", params={"grant_type": "pkce"},
                payload={"auth_code": code, "code_verifier": verifier},
            )
        _save_auth_session(session)
        st.query_params.clear()
        st.rerun()
    except Exception:
        st.query_params.clear()
        st.error("Google sign-in could not be completed. Please try again.")


handle_oauth_callback()
restore_from_cookies()

# ── Auth Helpers ───────────────────────────────────────────────────────────

def logout():
    """Sign out from Supabase, clear session state and cookies."""
    if SUPABASE_CONFIGURED and st.session_state.access_token:
        try:
            _supabase_auth_request("POST", "logout", token=st.session_state.access_token)
        except Exception as e:
            logger.warning(f"Supabase sign_out error (ignoring): {e}")

    _clear_auth_cookies()
    for key in [
        "is_authenticated", "access_token", "refresh_token", "user_email",
        "api_session_id", "vector_store_ready", "documents_info",
        "last_answer", "api_healthy", "api_checked_at",
        "active_tab", "selected_question", "ask_inner_tab", "suggestions",
    ]:
        default_map = {
            "is_authenticated": False,
            "vector_store_ready": False,
            "documents_info": {},
            "active_tab": 0,
            "ask_inner_tab": 0,
            "suggestions": [],
            "selected_question": "",
        }
        st.session_state[key] = default_map.get(key, None)

def _auth_headers() -> Dict[str, str]:
    """Return Authorization header if a token is present."""
    token = st.session_state.access_token
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}

# ── Auth UI ────────────────────────────────────────────────────────────────

def render_login_form():
    """Email + password login form."""
    st.subheader("Login")
    email = st.text_input("Email", key="login_email", placeholder="you@example.com")
    password = st.text_input("Password", type="password", key="login_password")

    if st.button("Login", type="primary", use_container_width=True, key="login_btn"):
        if not email.strip() or not password:
            st.error("Please enter email and password.")
            return
        if not SUPABASE_CONFIGURED:
            st.error("Cannot connect to authentication service. Check SUPABASE_URL and SUPABASE_ANON_KEY.")
            return
        try:
            with st.spinner("Signing in..."):
                resp = _supabase_auth_request(
                    "POST", "token", params={"grant_type": "password"},
                    payload={"email": email.strip(), "password": password},
                )
            if resp.get("user") and resp.get("access_token"):
                _save_auth_session(resp)
                with st.spinner("Loading your workspace..."):
                    import time
                    time.sleep(0.5)
                st.rerun()
            else:
                st.error("Login failed. Please check your credentials.")
        except Exception as e:
            msg = str(e).lower()
            if "invalid" in msg or "credentials" in msg or "password" in msg:
                st.error("Invalid email or password.")
            elif "not confirmed" in msg or "email" in msg and "confirm" in msg:
                st.warning("Please confirm your email before logging in.")
            elif "network" in msg or "connection" in msg:
                st.error("Cannot connect to authentication service.")
            else:
                st.error(f"Login error: {e}")


def render_signup_form():
    """Email + password sign-up form with validation."""
    st.subheader("Create Account")
    email = st.text_input("Email", key="signup_email", placeholder="you@example.com")
    password = st.text_input("Password", type="password", key="signup_password",
                              help="Minimum 6 characters")
    confirm = st.text_input("Confirm Password", type="password", key="signup_confirm")

    if st.button("Sign Up", type="primary", use_container_width=True, key="signup_btn"):
        if not email.strip() or not password or not confirm:
            st.error("All fields are required.")
            return
        if len(password) < 6:
            st.error("Password must be at least 6 characters.")
            return
        if password != confirm:
            st.error("Passwords do not match.")
            return
        if not SUPABASE_CONFIGURED:
            st.error("Cannot connect to authentication service. Check SUPABASE_URL and SUPABASE_ANON_KEY.")
            return
        try:
            with st.spinner("Creating account..."):
                resp = _supabase_auth_request(
                    "POST", "signup",
                    payload={"email": email.strip(), "password": password},
                )
            if resp.get("user"):
                if resp.get("access_token"):
                    _save_auth_session(resp)
                    st.rerun()
                else:
                    st.success("Account created! Check your email to confirm before logging in.")
            else:
                st.error("Sign up failed. Please try again.")
        except Exception as e:
            msg = str(e).lower()
            if "already registered" in msg or "already exists" in msg:
                st.error("An account with this email already exists. Please log in.")
            elif "network" in msg or "connection" in msg:
                st.error("Cannot connect to authentication service.")
            elif "password" in msg:
                st.error(f"Password error: {e}")
            else:
                st.error(f"Sign up error: {e}")


def render_login_page():
    """Centered login/signup card shown when not authenticated."""
    _, center, _ = st.columns([1, 1.2, 1])
    with center:
        st.markdown("## 📚 Research Assistant AI")
        st.markdown("Citation-aware research synthesis powered by Gemini")
        st.divider()

        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])
        with tab_login:
            render_login_form()
            if SUPABASE_CONFIGURED:
                st.divider()
                try:
                    google_url = _google_oauth_url()
                except Exception:
                    logger.exception("Could not prepare Google sign-in")
                    st.error("Google sign-in is temporarily unavailable. Please try again later.")
                else:
                    st.link_button(
                        "Continue with Google",
                        google_url,
                        use_container_width=True,
                    )
        with tab_signup:
            render_signup_form()

        if not SUPABASE_CONFIGURED:
            st.warning(
                "⚠️ SUPABASE_URL or SUPABASE_ANON_KEY not set. "
                "Auth is disabled — set these in your .env file."
            )

# ── History Tab ────────────────────────────────────────────────────────────

def render_history_tab():
    """Fetch and display past queries from the /history endpoint."""
    st.header("📜 Query History")

    if not st.session_state.access_token:
        st.warning("Not authenticated.")
        return

    try:
        with st.spinner("Loading history..."):
            resp = requests.get(
                f"{API_BASE_URL}/history",
                headers=_auth_headers(),
                timeout=15,
            )

        if resp.status_code == 401:
            st.error("Session expired. Please log in again.")
            logout()
            st.rerun()
            return

        resp.raise_for_status()
        data = resp.json()
        queries = data.get("queries", [])

    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {API_BASE_URL}.")
        return
    except Exception as e:
        st.error(f"Failed to load history: {e}")
        return

    if not queries:
        st.info("No history yet. Ask your first research question to see it here.")
        return

    st.markdown(f"**{len(queries)} past queries**")

    for i, entry in enumerate(queries):
        question = entry.get("question", "Unknown question")
        timestamp = entry.get("created_at", "")
        if timestamp:
            try:
                ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                timestamp = ts.strftime("%d %b %Y, %H:%M")
            except Exception:
                pass

        synthesis = entry.get("synthesis", {})
        rs = synthesis.get("research_synthesis", synthesis) if isinstance(synthesis, dict) else {}
        findings = rs.get("key_findings", []) if isinstance(rs, dict) else []

        def extract_text(item):
            return item.get("text", str(item)) if isinstance(item, dict) else str(item)

        with st.expander(f"**{question[:80]}{'...' if len(question) > 80 else ''}** — {timestamp}", expanded=False):
            st.markdown(f"**Question:** {question}")
            if timestamp:
                st.caption(f"Asked: {timestamp}")

            if findings:
                st.markdown("**Key Findings:**")
                for finding in findings[:3]:
                    st.write(f"• {extract_text(finding)}")

            with st.expander("View Full Synthesis JSON"):
                st.json(synthesis if synthesis else {"message": "No synthesis data stored."})

# ── API Helpers ────────────────────────────────────────────────────────────

def health_check() -> bool:
    now = datetime.now()
    if (
        st.session_state.api_checked_at is not None
        and (now - st.session_state.api_checked_at).seconds < 30
        and st.session_state.api_healthy is not None
    ):
        return st.session_state.api_healthy
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        result = response.status_code == 200
    except Exception:
        result = False
    st.session_state.api_healthy = result
    st.session_state.api_checked_at = now
    return result


def upload_documents(uploaded_files: list) -> Optional[Dict[str, Any]]:
    if not uploaded_files:
        st.error("No files selected")
        return None
    try:
        files = [("files", (f.name, f.getbuffer(), f.type)) for f in uploaded_files]
        with st.spinner("Uploading documents..."):
            response = requests.post(
                f"{API_BASE_URL}/upload",
                files=files,
                headers=_auth_headers(),
                timeout=API_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            st.session_state.api_session_id = data["session_id"]
            st.session_state.documents_info = {
                "count": data["file_count"],
                "size_mb": data["total_size_mb"],
                "files": data["supported_files"],
            }
            return data
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"Upload failed: {detail}")
        return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {API_BASE_URL}. Is FastAPI running?")
        return None
    except Exception as e:
        st.error(f"Upload error: {str(e)}")
        logger.error(f"Upload error: {e}", exc_info=True)
        return None


def process_documents() -> Optional[Dict[str, Any]]:
    if not st.session_state.api_session_id:
        st.error("No session found. Upload documents first.")
        return None
    try:
        with st.spinner("Processing documents — chunking, embedding, indexing..."):
            response = requests.post(
                f"{API_BASE_URL}/process",
                json={"session_id": st.session_state.api_session_id},
                headers=_auth_headers(),
                timeout=API_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            if data.get("status") == "success":
                st.session_state.vector_store_ready = True
            return data
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"Processing failed: {detail}")
        return None
    except Exception as e:
        st.error(f"Processing error: {str(e)}")
        logger.error(f"Processing error: {e}", exc_info=True)
        return None


def ask_question(question: str, domain: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if not st.session_state.vector_store_ready:
        st.error("Vector store not ready. Process documents first.")
        return None
    if not question.strip():
        st.error("Question cannot be empty")
        return None
    try:
        payload: Dict[str, Any] = {
            "session_id": st.session_state.api_session_id,
            "question": question,
        }
        if domain:
            payload["domain"] = domain
        with st.spinner("Generating synthesis..."):
            response = requests.post(
                f"{API_BASE_URL}/ask",
                json=payload,
                headers=_auth_headers(),
                timeout=API_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            st.session_state.last_answer = data
            return data
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"Question failed: {detail}")
        return None
    except Exception as e:
        st.error(f"Question error: {str(e)}")
        logger.error(f"Question error: {e}", exc_info=True)
        return None


def get_suggested_questions() -> Optional[Dict[str, Any]]:
    if not st.session_state.vector_store_ready:
        st.error("Vector store not ready. Process documents first.")
        return None
    try:
        with st.spinner("Generating suggested questions..."):
            response = requests.get(
                f"{API_BASE_URL}/suggested-questions",
                params={"session_id": st.session_state.api_session_id},
                headers=_auth_headers(),
                timeout=API_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()
    except Exception as e:
        st.error(f"Failed to get suggestions: {str(e)}")
        logger.error(f"Suggestions error: {e}", exc_info=True)
        return None


def reset_session() -> bool:
    if not st.session_state.api_session_id:
        return False
    try:
        requests.delete(
            f"{API_BASE_URL}/reset",
            params={"session_id": st.session_state.api_session_id},
            headers=_auth_headers(),
            timeout=10,
        )
    except Exception as e:
        logger.warning(f"Reset API call failed (ignoring): {e}")
    for key in [
        "api_session_id", "vector_store_ready", "documents_info",
        "last_answer", "active_tab", "selected_question",
        "suggestions", "ask_inner_tab",
    ]:
        default_map = {
            "vector_store_ready": False,
            "documents_info": {},
            "active_tab": 0,
            "ask_inner_tab": 0,
            "suggestions": [],
            "selected_question": "",
        }
        st.session_state[key] = default_map.get(key, None)
    return True


@st.cache_data(ttl=30)
def get_system_status() -> Optional[Dict[str, Any]]:
    try:
        response = requests.get(f"{API_BASE_URL}/status", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None

# ── UI Components ──────────────────────────────────────────────────────────

def render_header():
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("📚 Research Assistant AI")
        st.markdown("Upload research documents, ask questions, get citation-aware synthesis")
    with col2:
        st.markdown("<div style='padding-top: 1.4rem;'></div>", unsafe_allow_html=True)
        if st.button("🚪 Sign Out", use_container_width=True, key="header_signout"):
            logout()
            st.rerun()


def render_saved_collections():
    """Open or delete the signed-in user's persisted collections."""
    try:
        response = requests.get(f"{API_BASE_URL}/collections", headers=_auth_headers(), timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        st.caption("Saved collections are temporarily unavailable.")
        return
    if not data.get("enabled"):
        return
    with st.expander("Saved collections"):
        collections = data.get("collections", [])
        if not collections:
            st.caption("No saved collections yet. Process a document to save it.")
            return
        labels = {c["id"]: f"{c['created_at'][:10]} · {c['id'][:8]}" for c in collections}
        selected = st.selectbox("Collection", list(labels), format_func=labels.get)
        if st.button("Open collection", use_container_width=True):
            try:
                response = requests.post(f"{API_BASE_URL}/collections/{selected}/resume",
                                         headers=_auth_headers(), timeout=API_TIMEOUT)
                response.raise_for_status()
                result = response.json()
                st.session_state.api_session_id = result["session_id"]
                st.session_state.vector_store_ready = result["vector_store_ready"]
                st.session_state.documents_info = {"count": len(result["files"]),
                    "files": result["files"], "size_mb": result["size_mb"]}
                st.session_state.last_answer = None
                st.session_state.active_tab = 2 if result["vector_store_ready"] else 0
            except requests.RequestException:
                st.error("Could not open this collection.")
            else:
                st.rerun()
        confirmed = st.checkbox("Confirm permanent deletion", key=f"delete_confirm_{selected}")
        if st.button("Delete collection", disabled=not confirmed, use_container_width=True):
            try:
                response = requests.delete(f"{API_BASE_URL}/collections/{selected}",
                                           headers=_auth_headers(), timeout=15)
                response.raise_for_status()
                if st.session_state.api_session_id == selected:
                    st.session_state.api_session_id = None
                    st.session_state.vector_store_ready = False
                    st.session_state.documents_info = {}
                    st.session_state.last_answer = None
                    st.session_state.active_tab = 0
            except requests.RequestException:
                st.error("Could not delete this collection.")
            else:
                st.rerun()


def render_sidebar():
    with st.sidebar:
        # ── User info + logout ──
        st.markdown(f"👤 **{st.session_state.user_email or 'User'}**")
        if st.button("🚪 Logout", use_container_width=True, key="logout_btn"):
            logout()
            st.rerun()

        st.divider()
        st.header("📋 Session Info")

        if st.session_state.api_session_id:
            st.info(f"**Session:** `{st.session_state.api_session_id}`")
            info = st.session_state.documents_info
            if info:
                st.markdown(f"**Files:** {info.get('count', 0)}")
                st.markdown(f"**Size:** {info.get('size_mb', 0):.2f} MB")
            if st.session_state.vector_store_ready:
                st.success("✅ Vector store ready")
            if st.button("🔄 New Session", use_container_width=True):
                reset_session()
                st.rerun()
        else:
            st.info("No active session. Upload documents to start.")

        render_saved_collections()
        st.divider()
        st.header("📊 System Stats")
        status = get_system_status()
        if status:
            st.metric("Active Sessions", status.get("active_sessions", 0))
            st.metric("Docs Processed", status.get("total_documents_processed", 0))
            st.metric("Questions Asked", status.get("total_questions_asked", 0))
            uptime_hrs = status.get("system_uptime_seconds", 0) / 3600
            st.metric("Uptime (hrs)", f"{uptime_hrs:.1f}")
        else:
            st.warning("Stats unavailable")


def render_upload_tab():
    st.header("📤 Step 1: Upload Research Documents")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Supported formats: **PDF**, **TXT**, **Markdown**  
        Max size: 50 MB per file  
        Recommended: 3–10 related papers
        """)
    with col2:
        st.info("💡 More papers = better synthesis")

    uploaded_files = st.file_uploader(
        "Choose research documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📬 Upload", type="primary", use_container_width=True):
            if uploaded_files:
                result = upload_documents(uploaded_files)
                if result:
                    if result.get("unsupported_files"):
                        st.warning(f"Skipped: {result['unsupported_files']}")
                    st.session_state.active_tab = 1
                    st.rerun()
            else:
                st.warning("Please select at least one file")
    with col2:
        if st.session_state.api_session_id:
            st.info(f"✅ Session: `{st.session_state.api_session_id}`")


def render_process_tab():
    st.header("⚙️ Step 2: Process & Index Documents")

    if not st.session_state.api_session_id:
        st.warning("⬅️ Upload documents first (Step 1)")
        return

    if st.session_state.vector_store_ready:
        st.success("✅ Vector store ready")
        count = st.session_state.documents_info.get("count", 0)
        st.write(f"**{count}** document(s) indexed and ready for querying.")
        return

    st.markdown("""
    This step will:
    1. Extract text from your documents
    2. Split text into overlapping chunks
    3. Generate Google embeddings
    4. Index the chunks in the configured vector store
    """)

    if st.button("🔨 Process Documents", type="primary", use_container_width=True):
        result = process_documents()
        if result and result.get("status") == "success":
            st.success(result.get("message", "Processing complete"))
            st.json({
                "documents_processed": result["documents_processed"],
                "time_seconds": result["processing_time_seconds"],
            })
            st.session_state.active_tab = 2
            st.rerun()


def render_ask_tab():
    st.header("❓ Step 3: Ask Research Questions")

    if not st.session_state.vector_store_ready:
        st.warning("⬅️ Process documents first (Step 2)")
        return

    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "✏️ Custom Question",
            type="primary" if st.session_state.ask_inner_tab == 0 else "secondary",
            use_container_width=True,
        ):
            st.session_state.ask_inner_tab = 0
            st.rerun()
    with col2:
        if st.button(
            "💡 Suggested Questions",
            type="primary" if st.session_state.ask_inner_tab == 1 else "secondary",
            use_container_width=True,
        ):
            st.session_state.ask_inner_tab = 1
            st.rerun()

    st.divider()

    if st.session_state.ask_inner_tab == 0:
        question = st.text_area(
            "Enter your research question",
            value=st.session_state.selected_question,
            placeholder="e.g., What are the key advances in transformer architectures?",
            height=120,
            max_chars=500,
            key="question_input",
        )
        domain = st.selectbox(
            "Research Domain (optional)",
            options=[None, "machine_learning", "computer_vision",
                     "natural_language", "robotics", "cybersecurity",
                     "software_engineering"],
            format_func=lambda x: "Auto-detect" if x is None
                                  else x.replace("_", " ").title()
        )
        if st.button("🔍 Ask & Synthesize", type="primary", use_container_width=True):
            if question.strip():
                st.session_state.selected_question = ""
                result = ask_question(question, domain)
                if result:
                    render_answer(result, key_suffix="current")
            else:
                st.warning("Please enter a question")
    else:
        if st.button("🔄 Generate Suggestions", use_container_width=True):
            suggestions = get_suggested_questions()
            if suggestions:
                st.session_state.suggestions = suggestions.get("questions", [])

        suggestions = st.session_state.get("suggestions", [])
        if suggestions:
            st.markdown(f"**{len(suggestions)} suggestions — click any to use it:**")
            for idx, q in enumerate(suggestions):
                if st.button(f"▶ {q}", key=f"sug_{idx}", use_container_width=True):
                    st.session_state.selected_question = q
                    st.session_state.ask_inner_tab = 0
                    st.rerun()
        else:
            st.info("Click 'Generate Suggestions' to get question ideas from your documents.")

    if st.session_state.last_answer:
        st.divider()
        st.subheader("📖 Previous Result")
        render_answer(st.session_state.last_answer, key_suffix="previous")


def render_answer(result: Dict[str, Any], key_suffix: str = ""):
    st.divider()
    st.subheader("📖 Research Synthesis")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Processing Time (s)", f"{result.get('processing_time_seconds', 0):.1f}")
    with col2:
        q = result.get("question", "")
        st.metric("Question", (q[:40] + "...") if len(q) > 40 else q)

    raw = result.get("synthesis", {})
    synthesis = raw.get("research_synthesis", raw) if isinstance(raw, dict) else {}

    if not synthesis:
        st.warning("No synthesis returned")
        return

    def extract_text(item):
        return item.get("text", str(item)) if isinstance(item, dict) else str(item)

    fields = {
        "Findings":      [extract_text(f) for f in synthesis.get("key_findings", [])],
        "Gaps":          synthesis.get("research_gaps", []),
        "Contributions": synthesis.get("technical_contributions", []) or synthesis.get("methodology_insights", []),
        "Analysis":      synthesis.get("comparative_analysis", []) or synthesis.get("methodology_insights", []),
        "Metrics":       synthesis.get("performance_metrics", []),
    }

    if raw.get("fused_answer"):
        st.markdown("### 🔎 Answer (Local + Web)")

        # Source badge
        source = raw.get("source_attribution", "both")
        badge_color = {"local": "🟢", "web": "🔵", "both": "🟣", "declined": "🔴"}
        st.caption(f"{badge_color.get(source, '⚪')} Source: **{source.upper()}** — answered using {source} context")

        # Task 2: Escape HTML in fused_answer before rendering
        escaped_answer = html.escape(raw['fused_answer']).replace('\n', '<br/>')
        st.markdown(
            f"<div class='answer-card'>{escaped_answer}</div>",
            unsafe_allow_html=True,
        )

        # Web sources as proper clickable links
        if raw.get("web_sources"):
            with st.expander("🌐 Web sources used", expanded=False):
                for s in raw["web_sources"]:
                    st.markdown(f"**[{s['title']}]({s['url']})**")
                    st.caption(s.get("snippet", "")[:200])
                    st.divider()
        elif raw.get("web_findings"):
            with st.expander("🌐 Web sources used", expanded=False):
                for w in raw["web_findings"]:
                    st.markdown(f"- {w}")

        st.divider()

    syn_tabs = st.tabs([*fields.keys(), "Raw JSON"])

    for tab, (label, items) in zip(syn_tabs[:5], fields.items()):
        with tab:
            if items:
                for i, item in enumerate(items, 1):
                    st.write(f"{i}. {item}")
            else:
                st.info(f"No {label.lower()} in synthesis")

    with syn_tabs[5]:
        st.json(synthesis)

    st.download_button(
        label="💾 Download as JSON",
        data=json.dumps(result, indent=2),
        file_name=f"synthesis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        key=f"download_btn_{key_suffix}",
    )

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    # ── Auth gate ──
    if not st.session_state.is_authenticated:
        render_login_page()
        return

    render_header()
    render_sidebar()

    active = st.session_state.active_tab

    # Step progress indicator (Upload=0, Process=1, Ask=2, History=3)
    cols = st.columns(4)
    steps = [("📤 Upload", 0), ("⚙️ Process", 1), ("❓ Ask", 2), ("📜 History", 3)]
    for col, (label, idx) in zip(cols, steps):
        with col:
            if idx == active:
                st.success(f"▶ {label}")
            elif idx < active:
                st.info(f"✅ {label}")
            else:
                st.warning(f"○ {label}")
            # Clicking the progress indicator also switches tabs
            if st.button(label, key=f"nav_{idx}", use_container_width=True):
                st.session_state.active_tab = idx
                st.rerun()

    st.divider()

    if active == 0:
        render_upload_tab()
    elif active == 1:
        render_process_tab()
    elif active == 2:
        render_ask_tab()
    elif active == 3:
        render_history_tab()


if __name__ == "__main__":
    main()
