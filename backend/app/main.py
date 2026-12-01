"""FastAPI application factory and startup lifecycle."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from .config import Settings
from .database import create_database_engine, create_session_factory, initialize_database
from .middleware import UploadBodySizeLimitMiddleware
from .routes.analytics_routes import router as analytics_router
from .routes.customer_routes import router as customer_router
from .routes.prediction_routes import router as prediction_router
from .routes.credit_risk_routes import router as credit_risk_router
from .schemas import HealthResponse, ModelInfoResponse
from .services.prediction_service import ModelBundle, PredictionService, load_model_bundle


logger = logging.getLogger("finguard.api")


def create_app(
    settings: Settings | None = None,
    bundle_override: ModelBundle | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Startup is the only place model artifacts are loaded. Missing/invalid
        # files abort startup; no training fallback exists.
        bundle = bundle_override or load_model_bundle(settings)
        engine = create_database_engine(settings.database_url)
        try:
            initialize_database(engine)
            application.state.settings = settings
            application.state.model_bundle = bundle
            application.state.engine = engine
            application.state.session_factory = create_session_factory(engine)
            application.state.prediction_service = PredictionService(bundle)
            from .services.credit_risk_service import load_credit_bundle
            application.state.credit_risk_bundle = load_credit_bundle()
        except Exception:
            engine.dispose()
            logger.exception("FinGuard API startup initialization failed.")
            raise
        try:
            yield
        finally:
            engine.dispose()

    application = FastAPI(
        title="FinGuard AI — Churn Prediction API",
        description="Customer churn prediction and model risk explanations.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def sanitized_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Pydantic's default request error includes the submitted value. Keep
        # useful field/type messages while avoiding customer data echo in errors.
        details = [
            {key: error[key] for key in ("type", "loc", "msg") if key in error}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    application.state.settings = settings
    # Multipart parsing happens before the route handler. Bound the complete
    # body here so oversized uploads cannot be spooled before route validation.
    application.add_middleware(
        UploadBodySizeLimitMiddleware,
        max_body_bytes=settings.max_upload_bytes + 64 * 1024,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        # The frontend uses no cookie or HTTP-auth credentials. Keep cross-origin
        # requests limited to the configured origins without credential sharing.
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(prediction_router)
    application.include_router(customer_router)
    application.include_router(analytics_router)
    application.include_router(credit_risk_router)

    @application.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {"service": "FinGuard AI churn prediction API", "status": "available"}

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        model_available = getattr(request.app.state, "model_bundle", None) is not None
        database_available = False
        factory = getattr(request.app.state, "session_factory", None)
        if factory is not None:
            session = factory()
            try:
                session.execute(text("SELECT 1"))
                database_available = True
            except Exception:
                logger.exception("Database health check failed.")
            finally:
                session.close()
        okay = model_available and database_available
        return HealthResponse(
            status="ok" if okay else "degraded",
            database="available" if database_available else "unavailable",
            model="available" if model_available else "unavailable",
        )

    @application.get("/model/info", response_model=ModelInfoResponse, tags=["system"])
    def model_info(request: Request) -> ModelInfoResponse:
        bundle: ModelBundle | None = getattr(request.app.state, "model_bundle", None)
        if bundle is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model is unavailable.")
        raw_metrics: dict[str, Any] = bundle.metadata.get("selected_test_metrics", {})
        metric_names = ("accuracy", "precision", "recall", "f1", "roc_auc")
        metrics = {
            name: float(raw_metrics[name])
            for name in metric_names
            if isinstance(raw_metrics.get(name), (float, int))
        }
        return ModelInfoResponse(
            selected_model=str(bundle.metadata["selected_model"]),
            model_run_id=str(bundle.metadata["run_id"]),
            feature_count=len(bundle.feature_config["model_input_feature_order"]),
            positive_class=int(bundle.feature_config["positive_class"]),
            negative_class=int(bundle.feature_config["negative_class"]),
            evaluation_metrics=metrics,
        )

    return application


app = create_app()
