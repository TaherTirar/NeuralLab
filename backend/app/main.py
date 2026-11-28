import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .schemas import BackpropStep, Digit, LabeledTrace, TraceRequest, TrainingConfig
from .services.dataset import MNISTData
from .services.inference import ModelState, StaleRevision
from .services.training import Trainer, TrainingConflict

ROOT = Path(__file__).resolve().parents[2]


def create_app(state=None, dataset=None):
    if state is None:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        device = os.environ.get("NEURAL_LAB_DEVICE", "cpu")
        state = ModelState(device, ROOT / "checkpoints/session.pt", ROOT / "checkpoints/mnist-mlp.pt")
    if dataset is None:
        dataset = MNISTData(ROOT / "data")
    trainer = Trainer(state, dataset)

    @asynccontextmanager
    async def lifespan(_):
        yield
        await run_in_threadpool(trainer.shutdown)

    app = FastAPI(title="Neural Lab API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(TrainingConflict)
    @app.exception_handler(StaleRevision)
    async def conflict(_, error):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "device": str(state.device)}

    @app.get("/api/model/info")
    def model_info():
        return state.info()

    @app.get("/api/model/metrics")
    @app.get("/api/training/status")
    def metrics():
        return trainer.snapshot()

    @app.get("/api/mnist/sample")
    def sample(index: int | None = Query(default=None, ge=0, lt=10_000)):
        try:
            return dataset.sample(index)
        except (OSError, RuntimeError) as error:
            raise HTTPException(503, f"MNIST data is unavailable. Check the download connection and try again. {error}") from error

    @app.post("/api/predict")
    def predict(request: Digit):
        return state.predict(request)

    @app.post("/api/forward")
    def forward(request: TraceRequest):
        return state.predict(request, trace=True)

    @app.post("/api/backprop/preview")
    def preview(request: LabeledTrace):
        return trainer.backprop(request)

    @app.post("/api/backprop/step")
    def step(request: BackpropStep):
        return trainer.backprop(request, update=True)

    @app.post("/api/model/reset")
    def reset():
        return trainer.reset()

    @app.post("/api/training/start")
    def start(config: TrainingConfig):
        return trainer.start(config)

    @app.post("/api/training/pause")
    def pause():
        return trainer.control("pause")

    @app.post("/api/training/resume")
    def resume():
        return trainer.control("resume")

    @app.post("/api/training/stop")
    def stop():
        return trainer.control("stop")

    @app.websocket("/ws/training")
    async def stream(websocket: WebSocket):
        await websocket.accept()
        previous = None
        try:
            while True:
                current = await run_in_threadpool(trainer.snapshot)
                if current != previous:
                    await websocket.send_json(current)
                    previous = current
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.5)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    continue
        except (WebSocketDisconnect, OSError):
            return

    return app


app = create_app()
