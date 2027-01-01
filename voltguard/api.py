"""Read-only FastAPI backend and static dashboard. Every route is a GET."""
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse

from .config import ROOT, load, path
from .cpp_runtime import CppScorer
from .metrics import CONTENT_TYPE
from .models import Scorer
from .service import MonitorService
from .store import EventStore

INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(service: MonitorService | None = None, database=None, runtime="python") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        svc = service
        if svc is None:
            svc = MonitorService(CppScorer() if runtime == "cpp" else Scorer(), EventStore(database or ROOT / load("server")["database"]))
        app.state.svc = svc
        svc.start()
        yield
        svc.stop()
        if service is None and runtime == "cpp":
            svc.scorer.close()
        svc.store.close()

    app = FastAPI(title="VoltGuard", description="Read-only diagnostics prototype", lifespan=lifespan)

    def monitor(vin):
        m = app.state.svc.monitors.get(vin)
        if m is None:
            raise HTTPException(404, "unknown vehicle")
        return m

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(INDEX)

    @app.get("/metrics")
    def metrics():
        return Response(app.state.svc.metrics.text(), media_type=CONTENT_TYPE)

    @app.get("/api/vehicles")
    def vehicles():
        return [m.summary() for m in app.state.svc.monitors.values()]

    @app.get("/api/vehicles/{vin}")
    def vehicle(vin: str):
        return monitor(vin).detail()

    @app.get("/api/events")
    def events(vin: str | None = None, limit: int = Query(100, ge=1, le=1000), all_runs: bool = False):
        return app.state.svc.store.events(vin, limit, all_runs)

    @app.get("/api/fault-seen")
    def fault_seen():
        return app.state.svc.store.fault_seen()

    @app.get("/api/windows")
    def windows(vin: str | None = None, limit: int = Query(144, ge=1, le=2000)):
        return app.state.svc.store.windows(vin, limit)

    @app.get("/api/results")
    def results():
        return {p.stem: json.loads(p.read_text()) for p in sorted(path("results_dir").glob("*.json"))}

    return app
