"""Read-only FastAPI backend and static dashboard. Every route is a GET."""
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .config import path
from .models import Scorer
from .service import MonitorService
from .store import EventStore

INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(service: MonitorService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        svc = service
        if svc is None:             # one database per run, so replays never mix
            file = path("artifacts_dir") / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}.db"
            svc = MonitorService(Scorer(), EventStore(file))
        app.state.svc = svc
        svc.start()
        yield
        svc.stop()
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

    @app.get("/api/vehicles")
    def vehicles():
        return [m.summary() for m in app.state.svc.monitors.values()]

    @app.get("/api/vehicles/{vin}")
    def vehicle(vin: str):
        return monitor(vin).detail()

    @app.get("/api/events")
    def events(vin: str | None = None, limit: int = Query(100, ge=1, le=1000)):
        return app.state.svc.store.events(vin, limit)

    @app.get("/api/windows")
    def windows(vin: str | None = None, limit: int = Query(144, ge=1, le=2000)):
        return app.state.svc.store.windows(vin, limit)

    @app.get("/api/results")
    def results():
        return {p.stem: json.loads(p.read_text()) for p in sorted(path("results_dir").glob("*.json"))}

    return app
