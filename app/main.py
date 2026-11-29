import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import text

from app.config import get_settings
from app.db import get_sessionmaker
from app.inference import registry
from app.routers import admin, analytics, catalog, experiments, predict, predictions
from app.schemas import HealthOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).parent / "static"
REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "route"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        with get_sessionmaker()() as session:
            loaded = registry.load(settings, session)
        log.info("Models ready: %s", loaded or "none")
    except Exception:  # noqa: BLE001 - keep serving /health; /ready reports the problem
        log.exception("Model loading failed")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="ViT vs CNN Robustness API",
        version="1.0.0",
        description=(
            "Serves the ResNet34 and ViT-S/16 models trained on 13-band Sentinel-2 EuroSAT, applies the study's "
            "corruptions (band dropout, sensor noise, haze) on request, records every prediction in PostgreSQL, "
            "and exposes the experiment results and statistics."
        ),
        lifespan=lifespan,
    )
    if settings.cors_origin_list:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list,
                           allow_methods=["GET", "POST", "PUT"], allow_headers=["*"])

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        REQUESTS.labels(request.method, path, response.status_code).inc()
        LATENCY.labels(request.method, path).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed * 1000:.1f}"
        if path not in ("/health", "/metrics"):
            log.info("%s %s %s %.1fms id=%s", request.method, request.url.path, response.status_code,
                     elapsed * 1000, request_id)
        return response

    @app.get("/health", response_model=HealthOut, tags=["ops"], summary="Liveness")
    def health() -> HealthOut:
        return HealthOut(status="ok")

    @app.get("/ready", response_model=HealthOut, tags=["ops"], summary="Readiness: database reachable and models loaded",
             responses={503: {"model": HealthOut}})
    def ready():
        db = "ok"
        try:
            with get_sessionmaker()() as session:
                session.execute(text("SELECT 1"))
        except Exception:  # noqa: BLE001
            db = "unavailable"
        models = sorted(registry.models)
        ok = db == "ok" and bool(models)
        body = HealthOut(status="ok" if ok else "unavailable", database=db, models_loaded=models)
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    for r in (catalog.router, predict.router, predictions.router, experiments.router, analytics.router, admin.router):
        app.include_router(r)
    return app


app = create_app()
