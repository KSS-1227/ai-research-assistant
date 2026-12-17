"""
Endpoints:
  POST   /upload                - Upload research documents (PDF, TXT, MD)
  POST   /process               - Build vector index from uploaded docs
  POST   /ask                   - Ask a research question
  GET    /suggested-questions   - Get suggested research questions
  GET    /documents             - List uploaded documents for a session
  DELETE /documents/{id}        - Delete a specific document from session
  GET    /health                - Health check
  GET    /status                - System statistics and session info
  DELETE /reset                 - Clear session and vector index  DELETE /reset                 - Clear session and vector index
"""
import re
import os
import logging
import uuid
import secrets
import html
from dotenv import load_dotenv

# Load local configuration before importing modules that read environment
# variables at import time. Render supplies these through its environment.
load_dotenv()

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
from core.coordinator import ResearchCoordinator
from agents.orchestrator import smart_rag_answer
from contextlib import asynccontextmanager

# Optional logfire import — only used if LOGFIRE_TOKEN is set
try:
    import logfire
    _logfire_available = True
except ImportError:
    _logfire_available = False

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks, Security, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

try:
    from supabase import create_client, Client as SupabaseClient
    _supabase_available = True
except ImportError:
    _supabase_available = False

from core.coordinator import ResearchCoordinator
from oauth_pkce_store import OAuthPKCEStateError, OAuthPKCEStateStore, SupabaseOAuthPKCERepository
from core.pgvector_store import PgvectorStore
from config.settings import SystemConfig


def make_llm_call_fn(coordinator):
    """
    Wraps coordinator.llm.make_call() into the simple
    callable(prompt: str) -> str shape that agents expect.
    """
    def llm_call_fn(prompt: str) -> str:
        response = coordinator.llm.make_call(
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        if response is None:
            raise RuntimeError("LLM call returned None")
        return response.content
    return llm_call_fn

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Logfire remains optional for local use, and exports telemetry when a write
# token is configured. Instrumentation itself is enabled for local tracing too.
_logfire_configured = False
if _logfire_available:
    try:
        logfire.configure(
            service_name=os.getenv("LOGFIRE_SERVICE_NAME", "research-assistant-api"),
            service_version=os.getenv("LOGFIRE_SERVICE_VERSION", "1.0.0"),
            environment=os.getenv("LOGFIRE_ENVIRONMENT", "development"),
            send_to_logfire="if-token-present",
        )
        _logfire_configured = True
        logger.info(
            "Logfire configured | export=%s | environment=%s",
            bool(os.getenv("LOGFIRE_TOKEN")),
            os.getenv("LOGFIRE_ENVIRONMENT", "development"),
        )
    except Exception:
        logger.exception("Logfire configuration failed; continuing without telemetry")

# Supabase client — optional, only initialised when env vars are present
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

supabase: Optional[Any] = None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        logger.info("Supabase client initialized")
    except Exception as e:
        logger.warning(f"Supabase initialization failed: {e}")
        supabase = None
else:
    logger.info("Supabase not configured — running without auth/history")

OAUTH_STATE_API_KEY = os.getenv("OAUTH_STATE_API_KEY", "")
oauth_pkce_store = (
    OAuthPKCEStateStore(SupabaseOAuthPKCERepository(supabase)) if supabase else None
)

VECTOR_STORE_BACKEND = os.getenv("VECTOR_STORE_BACKEND", "faiss").lower()
if VECTOR_STORE_BACKEND not in {"faiss", "pgvector"}:
    raise RuntimeError("VECTOR_STORE_BACKEND must be faiss or pgvector")
if VECTOR_STORE_BACKEND == "pgvector" and supabase is None:
    raise RuntimeError("pgvector requires SUPABASE_URL and SUPABASE_SERVICE_KEY")
pgvector_store = (PgvectorStore(supabase, SystemConfig.DOCUMENT_CONFIG["embedding_model"])
                  if VECTOR_STORE_BACKEND == "pgvector" else None)

security = HTTPBearer(auto_error=False)

# ── Pydantic Models ───────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    session_id: str
    file_count: int
    total_size_mb: float
    supported_files: List[str]
    unsupported_files: List[str]
    message: str


class ProcessRequest(BaseModel):
    session_id: str


class ProcessResponse(BaseModel):
    session_id: str
    status: str
    documents_processed: int
    chunks_created: int = 0
    vector_store_size: int = 0
    processing_time_seconds: float
    message: str


class OAuthPKCEStartRequest(BaseModel):
    state: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    code_verifier: str = Field(pattern=r"^[A-Za-z0-9._~-]{43,128}$")


class OAuthPKCEStateRequest(BaseModel):
    state: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


async def require_oauth_state_key(x_oauth_state_key: Optional[str] = Header(default=None)):
    if not OAUTH_STATE_API_KEY:
        raise HTTPException(status_code=503, detail="OAuth state storage is not configured")
    if not x_oauth_state_key or not secrets.compare_digest(x_oauth_state_key, OAUTH_STATE_API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")


def get_oauth_pkce_store() -> OAuthPKCEStateStore:
    if oauth_pkce_store is None:
        raise HTTPException(status_code=503, detail="OAuth state storage is not configured")
    return oauth_pkce_store


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=5, max_length=500)
    domain: Optional[str] = Field(None)


class AskResponse(BaseModel):
    session_id: str
    question: str
    synthesis: Dict[str, Any]
    processing_time_seconds: float
    matching_papers: int = 0
    confidence_score: float = 0.0
    llm_calls: int = 0
    total_cost: float = 0.0


class SuggestedQuestionsResponse(BaseModel):
    session_id: str
    questions: List[str]
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    api_ready: bool


class StatusResponse(BaseModel):
    active_sessions: int
    total_documents_processed: int
    total_questions_asked: int
    system_uptime_seconds: float


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    uploaded_at: str
    size_kb: float


class DocumentListResponse(BaseModel):
    session_id: str
    document_count: int
    documents: List[DocumentInfo]


# ── Security Constants ────────────────────────────────────────────────────

MAX_FILES_PER_UPLOAD = 10
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,https://reasearchassistant.streamlit.app").split(",")

# ── Guardrails ────────────────────────────────────────────────────────────

PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|above|prior) instructions",
    r"disregard (all )?(previous|above|prior)",
    r"new instructions?:",
    r"system prompt:",
    r"you are now",
    r"forget (everything|all) (above|before)",
    r"act as if",
    r"override your instructions",
]

def detect_prompt_injection(text: str) -> List[str]:
    """Scan text for potential prompt injection patterns. Returns list of matches found."""
    findings = []
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            findings.append(pattern)
    return findings


# ── Session Management ────────────────────────────────────────────────────

class SessionState:
    """In-memory session state for a single client"""

    def __init__(self, session_id: str, api_key: str, owner_user_id: Optional[str] = None):
        self.session_id = session_id
        self.owner_user_id = owner_user_id
        self.created_at = datetime.now()
        self.last_accessed = datetime.now()
        self.coordinator = ResearchCoordinator(
            api_key, persistent_store=pgvector_store, collection_id=session_id,
            owner_id=owner_user_id,
        )
        self.documents_uploaded = 0
        self.documents_processed = 0
        self.questions_asked = 0
        self.vector_store_ready = False
        self.temp_dir: Optional[str] = None
        self.uploaded_files: Dict[str, DocumentInfo] = {}

    def update_access_time(self):
        self.last_accessed = datetime.now()

    def is_expired(self, timeout_minutes: int = 30) -> bool:
        return datetime.now() - self.last_accessed > timedelta(minutes=timeout_minutes)

    def cleanup(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            import shutil
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            logger.info(f"Cleaned up temp dir for session {self.session_id}")


class SessionManager:
    """Manages session lifecycle"""

    def __init__(self, max_sessions: int = 100):
        self.sessions: Dict[str, SessionState] = {}
        self.max_sessions = max_sessions
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        self.stats = {
            "total_sessions_created": 0,
            "total_documents_processed": 0,
            "total_questions_asked": 0,
        }
        self.startup_time = datetime.now()

    def create_session(self, owner_user_id: Optional[str] = None) -> SessionState:
        if not self.api_key:
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY GOOGLE_API_KEY not configured on server"
            )
        if len(self.sessions) >= self.max_sessions:
            self._cleanup_expired_sessions()

        # Task 4: Use secrets.token_urlsafe(16) for strong session IDs
        session_id = secrets.token_urlsafe(16)
        session = SessionState(session_id, self.api_key, owner_user_id)
        self.sessions[session_id] = session
        self.stats["total_sessions_created"] += 1
        logger.info(f"Created session: {session_id}")
        return session

    def get_session(self, session_id: str, owner_user_id: Optional[str] = None) -> SessionState:
        if session_id not in self.sessions and pgvector_store and owner_user_id:
            return self.resume_collection(session_id, owner_user_id)
        if session_id not in self.sessions:
            raise HTTPException(
                status_code=404,
                detail=f"Session '{session_id}' not found or expired"
            )
        session = self.sessions[session_id]
        if owner_user_id is not None and session.owner_user_id != owner_user_id:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        session.update_access_time()
        return session

    def resume_collection(self, collection_id: str, owner_id: str) -> SessionState:
        if pgvector_store is None:
            raise HTTPException(status_code=503, detail="Persistent storage is not enabled")
        loaded = pgvector_store.load_collection(collection_id, owner_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Saved collection not found")
        documents, chunks = loaded
        if collection_id in self.sessions:
            return self.get_session(collection_id, owner_id)
        session = SessionState(collection_id, self.api_key, owner_id)
        for doc in documents:
            session.uploaded_files[doc["id"]] = DocumentInfo(
                document_id=doc["id"], filename=doc["filename"],
                uploaded_at=doc["created_at"], size_kb=doc["size_kb"],
            )
        session.coordinator.document_processor.restore_documents(chunks, len(documents))
        session.documents_uploaded = session.documents_processed = len(documents)
        session.vector_store_ready = bool(chunks)
        self.sessions[collection_id] = session
        return session

    def delete_session(self, session_id: str, owner_user_id: Optional[str] = None) -> bool:
        if session_id in self.sessions:
            if owner_user_id is not None and self.sessions[session_id].owner_user_id != owner_user_id:
                return False
            self.sessions[session_id].cleanup()
            del self.sessions[session_id]
            logger.info(f"Deleted session: {session_id}")
            return True
        return False

    def _cleanup_expired_sessions(self):
        expired = [
            sid for sid, s in self.sessions.items()
            if s.is_expired()
        ]
        for sid in expired:
            self.delete_session(sid)
            logger.info(f"Auto-cleaned expired session: {sid}")

    def get_active_sessions_count(self) -> int:
        self._cleanup_expired_sessions()
        return len(self.sessions)

    def get_uptime_seconds(self) -> float:
        return (datetime.now() - self.startup_time).total_seconds()


# ── Global session manager ────────────────────────────────────────────────

session_manager: Optional[SessionManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global session_manager
    session_manager = SessionManager()
    logger.info("Session manager initialized")
    yield
    logger.info("Shutting down — cleaning sessions...")
    for sid in list(session_manager.sessions.keys()):
        session_manager.delete_session(sid)


# ── App ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Research Assistant API",
    description="REST API for the Research Assistant AI system",
    version="1.0.0",
    lifespan=lifespan,
)

if _logfire_configured:
    try:
        logfire.instrument_fastapi(app)
        logfire.instrument_httpx()
        logfire.instrument_requests()
    except Exception:
        logger.exception("Logfire instrumentation failed; continuing without telemetry")

# Rate limiter setup
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


def get_session_manager() -> SessionManager:
    if session_manager is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return session_manager


def _sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal. Returns safe name or raises HTTPException."""
    if not filename:
        raise HTTPException(status_code=400, detail="Filename cannot be empty")
    
    # Strip backslashes and get just the filename component
    safe_name = Path(filename.replace("\\", "/")).name
    
    # Reject . and ..
    if safe_name in (".", "..") or not safe_name:
        raise HTTPException(status_code=400, detail=f"Invalid filename: {filename}")
    
    return safe_name


def _assert_path_inside_dir(file_path: str, parent_dir: str) -> None:
    """Assert that file_path resolves inside parent_dir. Raises HTTPException if not."""
    try:
        resolved_file = Path(file_path).resolve()
        resolved_parent = Path(parent_dir).resolve()
        resolved_file.relative_to(resolved_parent)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Path traversal detected: file path escapes session directory"
        )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Security(security)
):
    """Verify Supabase JWT token and return user."""
    if supabase is None:
        raise HTTPException(status_code=503, detail="Supabase not configured")
    
    if credentials is None:
        raise HTTPException(status_code=401, detail="No authorization token provided")
    
    try:
        user = supabase.auth.get_user(credentials.credentials)
        if not user or not user.user:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user.user
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Authentication failed: {str(e)}")


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now().isoformat(),
        api_ready=session_manager is not None,
    )


@app.get("/collections", tags=["Documents"])
async def list_collections(current_user: Any = Depends(get_current_user)):
    if pgvector_store is None:
        return {"enabled": False, "collections": []}
    return {"enabled": True, "collections": pgvector_store.list_collections(str(current_user.id))}


@app.post("/collections/{collection_id}/resume", tags=["Documents"])
async def resume_collection(collection_id: str, current_user: Any = Depends(get_current_user),
                            sm: SessionManager = Depends(get_session_manager)):
    session = sm.resume_collection(collection_id, str(current_user.id))
    return {"session_id": session.session_id, "vector_store_ready": session.vector_store_ready,
            "files": [d.filename for d in session.uploaded_files.values()],
            "size_mb": sum(d.size_kb for d in session.uploaded_files.values()) / 1024}


@app.delete("/collections/{collection_id}", tags=["Documents"])
async def delete_collection(collection_id: str, current_user: Any = Depends(get_current_user),
                            sm: SessionManager = Depends(get_session_manager)):
    if pgvector_store is None:
        raise HTTPException(status_code=503, detail="Persistent storage is not enabled")
    if not pgvector_store.delete_collection(collection_id, str(current_user.id)):
        raise HTTPException(status_code=404, detail="Saved collection not found")
    sm.delete_session(collection_id, str(current_user.id))
    return {"message": "Saved collection deleted"}


@app.post("/oauth/pkce/start", status_code=204, tags=["Authentication"])
async def start_oauth_pkce(
    request: OAuthPKCEStartRequest,
    _: None = Depends(require_oauth_state_key),
    store: OAuthPKCEStateStore = Depends(get_oauth_pkce_store),
):
    try:
        store.create(request.state, request.code_verifier)
    except OAuthPKCEStateError:
        raise HTTPException(status_code=400, detail="Invalid OAuth state")
    except Exception:
        logger.exception("Could not store OAuth PKCE state")
        raise HTTPException(status_code=503, detail="OAuth state storage unavailable")


@app.post("/oauth/pkce/consume", tags=["Authentication"])
async def consume_oauth_pkce(
    request: OAuthPKCEStateRequest,
    _: None = Depends(require_oauth_state_key),
    store: OAuthPKCEStateStore = Depends(get_oauth_pkce_store),
):
    try:
        return {"code_verifier": store.consume(request.state)}
    except OAuthPKCEStateError:
        raise HTTPException(status_code=410, detail="OAuth sign-in session expired")
    except Exception:
        logger.exception("Could not consume OAuth PKCE state")
        raise HTTPException(status_code=503, detail="OAuth state storage unavailable")


@app.get("/history", tags=["Research"])
async def get_history(
    credentials: HTTPAuthorizationCredentials = Security(security),
):
    """Get query history for authenticated user."""
    if supabase is None:
        raise HTTPException(status_code=503, detail="Supabase not configured")

    if credentials is None:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        user = supabase.auth.get_user(credentials.credentials)
        if not user or not user.user:
            raise HTTPException(status_code=401, detail="Invalid token")

        result = supabase.table("queries")\
            .select("*")\
            .eq("user_id", str(user.user.id))\
            .order("created_at", desc=True)\
            .limit(20)\
            .execute()

        return {
            "user_id": str(user.user.id),
            "queries": result.data,
            "count": len(result.data)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"History fetch failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fetch history: {str(e)}")


@app.get("/", tags=["Info"])
async def root():
    return {
        "name": "Research Assistant API",
        "version": "1.0.0",
        "docs": "/docs",
        "workflow": [
            "1. POST /upload",
            "2. POST /process",
            "3. POST /ask",
            "4. GET /suggested-questions",
            "5. DELETE /reset",
        ]
    }


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
@limiter.limit("5/minute")
async def upload_documents(
    request: Request,
    files: List[UploadFile] = File(...),
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> UploadResponse:
    """Upload research documents. Creates a new session."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    # Task 5: Reject early if too many files
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum {MAX_FILES_PER_UPLOAD} files per upload."
        )

    allowed_extensions = {".pdf", ".txt", ".md"}
    for file in files:
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            continue
        if hasattr(file, "size") and file.size and file.size > 50 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"File {file.filename} exceeds 50 MB limit"
            )

    session = sm.create_session(str(current_user.id))
    session.temp_dir = tempfile.mkdtemp(prefix=f"research_{session.session_id}_")

    supported_files = []
    unsupported_files = []
    total_size_mb = 0.0
    seen_names = set()

    try:
        for file in files:
            file_ext = Path(file.filename).suffix.lower()

            if file_ext not in allowed_extensions:
                unsupported_files.append(file.filename)
                continue

            try:
                safe_name = _sanitize_filename(file.filename)
            except HTTPException:
                unsupported_files.append(f"{file.filename} (invalid name)")
                continue
            
            if safe_name in seen_names:
                prefix = secrets.token_hex(4)
                safe_name = f"{prefix}_{safe_name}"
            seen_names.add(safe_name)

            contents = b""
            chunk_size = 1024 * 1024
            bytes_read = 0
            max_bytes = 50 * 1024 * 1024
            
            try:
                while True:
                    chunk = await file.read(chunk_size)
                    if not chunk:
                        break
                    bytes_read += len(chunk)
                    if bytes_read > max_bytes:
                        raise HTTPException(
                            status_code=400,
                            detail=f"File {file.filename} exceeds 50 MB limit"
                        )
                    contents += chunk
            except HTTPException:
                raise
            
            size_mb = len(contents) / (1024 * 1024)

            file_path = os.path.join(session.temp_dir, safe_name)
            _assert_path_inside_dir(file_path, session.temp_dir)
            
            with open(file_path, "wb") as f:
                f.write(contents)

            supported_files.append(safe_name)
            total_size_mb += size_mb
            session.documents_uploaded += 1
            doc_id = secrets.token_hex(4)
            session.uploaded_files[doc_id] = DocumentInfo(
                document_id=doc_id,
                filename=safe_name,
                uploaded_at=datetime.now().isoformat(),
                size_kb=round(size_mb * 1024, 2),
            )

        if not supported_files:
            sm.delete_session(session.session_id)
            raise HTTPException(
                status_code=400,
                detail="No valid files. Supported: .pdf, .txt, .md"
            )

        logger.info(
            f"Session {session.session_id}: uploaded {len(supported_files)} files "
            f"({total_size_mb:.2f} MB)"
        )

        return UploadResponse(
            session_id=session.session_id,
            file_count=len(supported_files),
            total_size_mb=round(total_size_mb, 3),
            supported_files=supported_files,
            unsupported_files=unsupported_files,
            message=f"Uploaded {len(supported_files)} file(s). Next: POST /process",
        )

    except HTTPException:
        raise
    except Exception as e:
        sm.delete_session(session.session_id)
        logger.error(f"Upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/process", response_model=ProcessResponse, tags=["Documents"])
async def process_documents(
    req: ProcessRequest,
    background_tasks: BackgroundTasks,                   # ✅ fixed — no default
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> ProcessResponse:
    """Process uploaded documents and index them in the configured vector store."""
    session = sm.get_session(req.session_id, str(current_user.id))

    if session.vector_store_ready:
        raise HTTPException(status_code=409, detail="This collection is already indexed")

    if session.documents_uploaded == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded for this session"
        )

    if not session.temp_dir or not os.path.exists(session.temp_dir):
        raise HTTPException(
            status_code=400,
            detail="Session temp directory missing — please re-upload"
        )

    start_time = datetime.now()

    try:
        if pgvector_store:
            pgvector_store.ensure_collection(session.session_id, str(current_user.id))
            session.coordinator.document_processor.reset_processor()
        docs_processed = 0
        for filename in os.listdir(session.temp_dir):
            file_path = os.path.join(session.temp_dir, filename)
            if not os.path.isfile(file_path):
                continue

           # ✅ Using actual coordinator method: process_document()
            info = next((d for d in session.uploaded_files.values() if d.filename == filename), None)
            if info is None:
                continue
            result = session.coordinator.process_document(
                file_path, original_filename=filename, document_id=info.document_id, size_kb=info.size_kb
            )
            if not result.get("success"):
                raise RuntimeError("Document processing failed")
            docs_processed += 1
            logger.info(f"Processed: {filename} → {result}")

            # Guardrail: check for prompt injection patterns
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content_sample = f.read(5000)  # check first 5000 chars
                injection_findings = detect_prompt_injection(content_sample)
                if injection_findings:
                    logger.warning(
                        f"⚠️ Potential prompt injection in '{filename}': "
                        f"{len(injection_findings)} pattern(s) matched"
                    )
            except Exception:
                pass  # binary files (PDFs) can't be read as text directly — skip

        if not docs_processed:
            raise RuntimeError("No documents were processed")
        if pgvector_store:
            pgvector_store.mark_ready(session.session_id, str(current_user.id))
        session.documents_processed = docs_processed
        session.vector_store_ready = True
        sm.stats["total_documents_processed"] += docs_processed

        processing_time = (datetime.now() - start_time).total_seconds()

        # Clean up temp files after response is sent
        background_tasks.add_task(session.cleanup)

        logger.info(
            f"Session {req.session_id}: processed {docs_processed} docs "
            f"in {processing_time:.2f}s"
        )

        stats = session.coordinator.document_processor.processing_stats
        return ProcessResponse(
            session_id=req.session_id,
            status="success",
            documents_processed=docs_processed,
            chunks_created=stats.get("total_chunks", 0),
            vector_store_size=stats.get("vector_store_size", 0),
            processing_time_seconds=round(processing_time, 2),
            message=f"Processed {docs_processed} document(s). Next: POST /ask",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=True)
        if pgvector_store and not session.vector_store_ready:
            try:
                pgvector_store.delete_collection(session.session_id, str(current_user.id))
            except Exception:
                logger.warning("Could not remove incomplete collection", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post("/ask", response_model=AskResponse, tags=["Research"])
@limiter.limit("10/minute")
async def ask_question(
    request: Request,
    req: AskRequest,
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> AskResponse:
    """Ask a research question. Returns structured synthesis."""

    # Guardrail: check question FIRST before any session lookup
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    injection_findings = detect_prompt_injection(req.question)
    if injection_findings:
        logger.warning(
            f"⚠️ Potential prompt injection in question: {req.question[:100]}"
        )
        raise HTTPException(
            status_code=400,
            detail="Question contains disallowed content and cannot be processed."
        )

    # Scrub token from logs
    if _logfire_configured:
        logfire.info(
            "ask_request",
            question_length=len(req.question),
            session_id=req.session_id,
        )

    session = sm.get_session(req.session_id, str(current_user.id))

    if not session.vector_store_ready:
        raise HTTPException(
            status_code=400,
            detail="Vector store not ready. Run POST /process first."
        )

    start_time = datetime.now()

    try:
        # ✅ Smart RAG routing via orchestrator
        from agents.orchestrator import smart_rag_answer

        smart_result = smart_rag_answer(
            question=req.question,
            coordinator=session.coordinator,
            llm_call_fn=make_llm_call_fn(session.coordinator),
            has_documents=session.documents_processed > 0,
        )

        if smart_result.declined:
            raise HTTPException(
                status_code=422,
                detail=smart_result.decline_reason or "Question is out of scope for this assistant."
            )

        result = smart_result.synthesis

        processing_time = (datetime.now() - start_time).total_seconds()
        session.questions_asked += 1
        sm.stats["total_questions_asked"] += 1

        # Normalize result to dict
        if hasattr(result, "dict"):
            synthesis = result.dict()
        elif isinstance(result, dict):
            synthesis = result
        else:
            synthesis = {"raw": str(result)}

        logger.info(
            f"Session {req.session_id}: answered in {processing_time:.2f}s"
        )
        # Save query against the user authenticated by the verified Bearer token.
        if supabase:
            try:
                user_id = str(current_user.id)
                supabase.table("queries").insert({
                    "user_id": user_id,
                    "question": req.question,
                    "synthesis": synthesis,
                    "processing_time_seconds": round(processing_time, 2)
                }).execute()
                logger.info(f"Query saved for user {user_id[:8]}...")
            except Exception as e:
                logger.warning(f"Failed to save query: {e}")

        perf = synthesis.get("performance_metrics", {}) if isinstance(synthesis, dict) else {}
        return AskResponse(
            session_id=req.session_id,
            question=req.question,
            synthesis=synthesis,
            processing_time_seconds=round(processing_time, 2),
            matching_papers=perf.get("papers_analyzed", 0),
            confidence_score=perf.get("retrieval_confidence", 0.0),
            llm_calls=perf.get("total_llm_calls", 0),
            total_cost=perf.get("estimated_cost", 0.0),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Question failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Question failed: {str(e)}")


@app.get("/suggested-questions", response_model=SuggestedQuestionsResponse, tags=["Research"])
async def get_suggested_questions(
    session_id: str,
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> SuggestedQuestionsResponse:
    """Get suggested research questions from uploaded documents."""
    session = sm.get_session(session_id, str(current_user.id))

    if not session.vector_store_ready:
        raise HTTPException(
            status_code=400,
            detail="Vector store not ready. Run POST /process first."
        )

    try:
        search_queries = [
            "methodology approach algorithm",
            "results accuracy performance evaluation",
            "problem statement challenge limitation",
            "future work extension proposed",
            "key findings conclusion contribution"
        ]

        seen_questions: set = set()
        questions = []

        for search_query in search_queries:
            if len(questions) >= 5:
                break

            try:
                docs_response = session.coordinator.search_uploaded_documents(search_query)
            except Exception as se:
                logger.warning(f"Suggestions search failed for '{search_query}': {se}")
                continue

            # Handle both list and dict return shapes
            chunks = []
            if isinstance(docs_response, list):
                chunks = docs_response
            elif isinstance(docs_response, dict):
                chunks = docs_response.get("results", []) or docs_response.get("documents", [])

            logger.info(f"Suggestions | query='{search_query}' chunks_returned={len(chunks)}")

            # Log first chunk structure to diagnose type/key issues
            if chunks:
                first = chunks[0]
                logger.info(
                    f"Suggestions | chunk type={type(first).__name__} "
                    f"keys={list(first.keys()) if isinstance(first, dict) else 'N/A'} "
                    f"content_len={len(first.get('content', '') if isinstance(first, dict) else str(first))}"
                )

            for chunk in chunks[:3]:  # increased from 2 to 3 per query
                if len(questions) >= 5:
                    break

                # Robust text extraction — handles dict, LangChain Document, or str
                if isinstance(chunk, dict):
                    text = chunk.get("content", "") or chunk.get("page_content", "") or chunk.get("text", "")
                elif hasattr(chunk, "page_content"):
                    text = chunk.page_content
                elif isinstance(chunk, str):
                    text = chunk
                else:
                    logger.warning(f"Suggestions | unknown chunk type: {type(chunk)}")
                    continue

                text = text.replace("\n", " ").strip()
                text_lower = text.lower()

                logger.info(f"Suggestions | chunk text preview: {text[:80]}")

                if len(text) < 20:  # lowered from 30 to catch shorter chunks
                    continue

                question = None

                if any(k in text_lower for k in ["propose", "method", "algorithm", "approach", "technique", "framework"]):
                    question = "What methodology or technique is proposed in this research?"

                elif any(k in text_lower for k in ["result", "accurac", "performance", "achiev", "outperform", "%", "score", "f1", "precision", "recall"]):
                    question = "What performance results and metrics are reported in this research?"

                elif any(k in text_lower for k in ["problem", "challeng", "limitation", "drawback", "issue", "difficult"]):
                    question = "What are the key challenges and limitations identified in this study?"

                elif any(k in text_lower for k in ["future", "extend", "improve", "recommend", "further"]):
                    question = "What future research directions are suggested by the authors?"

                elif any(k in text_lower for k in ["dataset", "data", "experiment", "train", "test", "evaluat"]):
                    question = "What datasets and experimental setup were used in this research?"

                elif any(k in text_lower for k in ["conclusion", "summary", "contribut", "finding", "novel"]):
                    question = "What are the main contributions and conclusions of this research?"

                else:
                    sentences = text.split(".")
                    first_sentence = sentences[0].strip() if sentences else ""
                    if len(first_sentence) > 20:
                        question = f"What does this research reveal about: {first_sentence[:60]}?"
                    else:
                        # Last resort — any non-empty chunk gets a generic research question
                        question = "What are the key concepts discussed in this research?"

                if question and question not in seen_questions:
                    seen_questions.add(question)
                    questions.append(question)

        # Fill remaining slots from fallback pool
        fallback_questions = [
            "What is the main research problem addressed in these papers?",
            "What methodology was used to conduct this research?",
            "What are the key experimental results and findings?",
            "What are the limitations acknowledged by the authors?",
            "What future research directions are recommended?",
        ]
        for q in fallback_questions:
            if len(questions) >= 5:
                break
            if q not in seen_questions:
                questions.append(q)
                seen_questions.add(q)

        logger.info(f"Generated {len(questions)} unique questions for session {session_id}")

        return SuggestedQuestionsResponse(
            session_id=session_id,
            questions=questions[:5],
            message=f"Generated {len(questions)} suggested questions.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Suggestions failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed: {str(e)}")


@app.get("/status", response_model=StatusResponse, tags=["System"])
async def get_status(
    sm: SessionManager = Depends(get_session_manager)
) -> StatusResponse:
    """Get system status and stats."""
    return StatusResponse(
        active_sessions=sm.get_active_sessions_count(),
        total_documents_processed=sm.stats["total_documents_processed"],
        total_questions_asked=sm.stats["total_questions_asked"],
        system_uptime_seconds=round(sm.get_uptime_seconds(), 1),
    )


@app.delete("/reset", tags=["Session"])
async def reset_session(
    session_id: str,
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> Dict[str, str]:
    """Delete session and clean up all resources."""
    success = sm.delete_session(session_id, str(current_user.id))
    if success:
        return {"message": f"Session {session_id} reset successfully"}
    raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(
    session_id: str,
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> DocumentListResponse:
    """List all uploaded documents for a session."""
    session = sm.get_session(session_id, str(current_user.id))
    return DocumentListResponse(
        session_id=session_id,
        document_count=len(session.uploaded_files),
        documents=list(session.uploaded_files.values()),
    )


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(
    document_id: str,
    session_id: str,
    current_user: Any = Depends(get_current_user),
    sm: SessionManager = Depends(get_session_manager),
) -> Dict[str, str]:
    """Delete a specific document from the session by document_id.
    Note: rebuilds the FAISS index after removal."""
    session = sm.get_session(session_id, str(current_user.id))

    if document_id not in session.uploaded_files:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found in session '{session_id}'"
        )

    filename = session.uploaded_files[document_id].filename
    if pgvector_store and session.vector_store_ready:
        if not pgvector_store.delete_document(session_id, str(current_user.id), document_id):
            raise HTTPException(status_code=404, detail="Stored document not found")
        loaded = pgvector_store.load_collection(session_id, str(current_user.id))
        if loaded is None:
            raise HTTPException(status_code=404, detail="Saved collection not found")
        documents, chunks = loaded
        session.coordinator.document_processor.document_topic = "unknown topic"
        session.coordinator.document_processor.restore_documents(chunks, len(documents))
    del session.uploaded_files[document_id]
    session.documents_uploaded = len(session.uploaded_files)

    if pgvector_store:
        if session.temp_dir:
            path = os.path.join(session.temp_dir, filename)
            if os.path.isfile(path):
                os.unlink(path)
        session.documents_processed = session.documents_uploaded if session.vector_store_ready else 0
        session.vector_store_ready = bool(session.documents_processed)
        return {"message": f"Document '{filename}' deleted."}

    # Reset vector store so stale chunks from deleted doc are cleared
    session.coordinator.document_processor.reset_processor()
    session.vector_store_ready = False
    session.documents_processed = 0

    logger.info(f"Session {session_id}: deleted document {document_id} ({filename})")

    return {
        "message": f"Document '{filename}' deleted.",
        "warning": "Vector index cleared. Run POST /process again to rebuild from remaining documents."
    }

# ── Run directly ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fastapi_app:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        workers=1,                          # ✅ 1 worker — safe for containers
        reload=False,
        log_level="info",
    )
