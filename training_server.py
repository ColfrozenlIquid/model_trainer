"""
GPU Training Server for Raspberry Pi
Accepts training data, trains TensorFlow/Keras models, returns trained models
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Header, BackgroundTasks, Request
from fastapi.responses import FileResponse, JSONResponse
import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
import json
import uuid
import traceback
from datetime import datetime
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="GPU Training Server")

# Directories
UPLOAD_DIR = Path("/tmp/uploads")
MODEL_DIR = Path("/models")
UPLOAD_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Security token from environment
SECRET_TOKEN = os.environ.get("TRAINING_TOKEN", "change-me-in-production")

# Training job tracking
training_jobs = {}


# ---------------------------------------------------------------------------
# Global exception handler — ensures ALL unhandled exceptions return JSON
# with a full traceback so the client can diagnose without server access.
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error(f"Unhandled exception on {request.url}: {tb}")
    return JSONResponse(
        status_code=500,
        content={
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": tb,
            "detail": (
                "An unexpected server error occurred. The full traceback above "
                "describes exactly what went wrong. No server access is needed to "
                "diagnose this — fix the issue on your end and retry."
            ),
        },
    )


# ---------------------------------------------------------------------------
# Auth helper — called explicitly in each route so the error message is clear
# ---------------------------------------------------------------------------
def verify_token(authorization: str | None) -> None:
    """Raise 401 with a descriptive message if the token is missing or wrong."""
    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail=(
                "Missing Authorization header. "
                "Send: Authorization: Bearer <your-token>"
            ),
        )
    if authorization != f"Bearer {SECRET_TOKEN}":
        raise HTTPException(
            status_code=401,
            detail=(
                "Invalid token. Expected format: 'Bearer <token>'. "
                "Check the TRAINING_TOKEN environment variable on the server "
                "matches the token you are sending."
            ),
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Health check endpoint"""
    gpus = tf.config.list_physical_devices('GPU')
    return {
        "status": "online",
        "tensorflow_version": tf.__version__,
        "gpus_available": len(gpus),
        "gpu_names": [gpu.name for gpu in gpus],
    }


@app.post("/train")
async def train_model(
    background_tasks: BackgroundTasks,
    training_data: UploadFile = File(...),
    config: UploadFile = File(...),
    authorization: str = Header(None),
):
    """
    Start a training job.

    Multipart fields:
    - training_data: NPZ file with keys x_train, y_train, and optionally x_val, y_val
    - config: JSON file — see /config-schema for full documentation

    Returns a job_id you can poll with GET /status/{job_id}.
    """
    verify_token(authorization)

    # Validate file types up front so the client gets an immediate clear error
    if not training_data.filename.endswith(".npz"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"training_data must be a .npz file, got '{training_data.filename}'. "
                "Save your arrays with: np.savez('data.npz', x_train=x, y_train=y)"
            ),
        )
    if not config.filename.endswith(".json"):
        raise HTTPException(
            status_code=422,
            detail=f"config must be a .json file, got '{config.filename}'.",
        )

    job_id = str(uuid.uuid4())
    data_path = UPLOAD_DIR / f"{job_id}_data.npz"
    config_path = UPLOAD_DIR / f"{job_id}_config.json"

    data_bytes = await training_data.read()
    config_bytes = await config.read()

    # Validate JSON before accepting the job
    try:
        config_obj = json.loads(config_bytes)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=422,
            detail=f"config is not valid JSON: {e}",
        )

    # Quick sanity-check the config for known required fields
    _validate_config(config_obj)

    with open(data_path, "wb") as f:
        f.write(data_bytes)
    with open(config_path, "wb") as f:
        f.write(config_bytes)

    training_jobs[job_id] = {
        "status": "queued",
        "started_at": datetime.now().isoformat(),
        "progress": 0,
    }

    background_tasks.add_task(run_training, job_id, data_path, config_path)

    return {"job_id": job_id, "status": "queued", "message": "Training job queued"}


@app.get("/status/{job_id}")
async def get_status(job_id: str, authorization: str = Header(None)):
    """Check training job status. When status is 'failed', 'error' contains a full diagnosis."""
    verify_token(authorization)

    if job_id not in training_jobs:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found. Jobs are lost on server restart.",
        )

    return training_jobs[job_id]


@app.get("/download/{job_id}")
async def download_model(job_id: str, authorization: str = Header(None)):
    """Download a trained model as an .h5 file once status is 'completed'."""
    verify_token(authorization)

    if job_id not in training_jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    job = training_jobs[job_id]
    if job["status"] == "failed":
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Training failed — no model to download.",
                "error": job.get("error"),
                "error_type": job.get("error_type"),
                "traceback": job.get("traceback"),
            },
        )
    if job["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Training is not completed yet (status: {job['status']}).",
        )

    model_path = MODEL_DIR / f"{job_id}_model.h5"
    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Model file missing on disk despite completed status. "
                "The server may have been restarted between training and download."
            ),
        )

    return FileResponse(
        model_path,
        media_type="application/octet-stream",
        filename=f"model_{job_id}.h5",
    )


@app.get("/config-schema")
async def config_schema():
    """Returns documentation for the config JSON format."""
    return {
        "description": "All fields are optional unless marked required.",
        "fields": {
            "input_shape": {"type": "list[int]", "default": [784], "example": [128, 9]},
            "num_classes": {"type": "int", "required": True, "example": 4},
            "optimizer": {"type": "str", "default": "adam", "example": "adam"},
            "loss": {
                "type": "str",
                "default": "sparse_categorical_crossentropy",
                "note": "Use sparse_categorical_crossentropy if y_train is integer labels.",
            },
            "metrics": {"type": "list[str]", "default": ["accuracy"]},
            "epochs": {"type": "int", "default": 10},
            "batch_size": {"type": "int", "default": 32},
            "architecture": {
                "type": "list[dict]",
                "note": "Optional. If omitted, a default Dense network is built.",
                "layer_types": ["Dense", "Conv2D", "MaxPooling2D", "Flatten", "Dropout", "BatchNormalization", "LSTM", "GRU"],
                "example": [
                    {"type": "Dense", "units": 128, "activation": "relu"},
                    {"type": "Dropout", "rate": 0.2},
                    {"type": "Dense", "units": 4, "activation": "softmax"},
                ],
            },
        },
    }


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _validate_config(config: dict) -> None:
    """Raise HTTPException 422 with a clear message if config is unusable."""
    if "num_classes" not in config and "architecture" not in config:
        raise HTTPException(
            status_code=422,
            detail=(
                "config must include 'num_classes' (e.g. 4) OR a custom 'architecture'. "
                "See GET /config-schema for full documentation."
            ),
        )

    if "architecture" in config:
        arch = config["architecture"]
        if not isinstance(arch, list) or len(arch) == 0:
            raise HTTPException(
                status_code=422,
                detail="'architecture' must be a non-empty list of layer dicts.",
            )
        valid_types = {"Dense", "Conv2D", "MaxPooling2D", "Flatten", "Dropout",
                       "BatchNormalization", "LSTM", "GRU"}
        for i, layer in enumerate(arch):
            if "type" not in layer:
                raise HTTPException(
                    status_code=422,
                    detail=f"architecture[{i}] is missing required key 'type'. "
                           f"Valid types: {sorted(valid_types)}",
                )
            if layer["type"] not in valid_types:
                raise HTTPException(
                    status_code=422,
                    detail=f"architecture[{i}] has unknown type '{layer['type']}'. "
                           f"Valid types: {sorted(valid_types)}",
                )


# ---------------------------------------------------------------------------
# Training worker
# ---------------------------------------------------------------------------

def run_training(job_id: str, data_path: Path, config_path: Path):
    """Execute the training job in a background thread."""
    try:
        logger.info(f"Starting training job {job_id}")
        training_jobs[job_id]["status"] = "running"

        # ------------------------------------------------------------------
        # Load and validate training data
        # ------------------------------------------------------------------
        try:
            data = np.load(data_path)
        except Exception as e:
            raise ValueError(
                f"Could not load training data NPZ file: {e}. "
                "Ensure the file was saved with np.savez() and contains at least "
                "'x_train' and 'y_train' arrays."
            )

        missing = [k for k in ("x_train", "y_train") if k not in data]
        if missing:
            raise ValueError(
                f"NPZ file is missing required keys: {missing}. "
                f"Keys found: {list(data.keys())}. "
                "Save with: np.savez('data.npz', x_train=X, y_train=y)"
            )

        x_train = data["x_train"]
        y_train = data["y_train"]
        x_val = data["x_val"] if "x_val" in data else None
        y_val = data["y_val"] if "y_val" in data else None

        logger.info(f"Data loaded: x_train={x_train.shape}, y_train={y_train.shape}")

        # Check for NaN/Inf in input data
        if np.any(~np.isfinite(x_train)):
            bad_count = np.sum(~np.isfinite(x_train))
            raise ValueError(
                f"x_train contains {bad_count} NaN or Inf values. "
                "Clean your data before training: x_train = np.nan_to_num(x_train)"
            )

        num_classes = len(np.unique(y_train))
        if num_classes < 2:
            raise ValueError(
                f"y_train has only {num_classes} unique class(es): {np.unique(y_train).tolist()}. "
                "At least 2 classes are required for classification. "
                "Check that your dataset includes multiple movement types."
            )

        logger.info(f"Detected {num_classes} classes in training data")

        # ------------------------------------------------------------------
        # Load config
        # ------------------------------------------------------------------
        with open(config_path, "r") as f:
            config = json.load(f)

        # ------------------------------------------------------------------
        # Build model — use a deep copy of architecture so .pop() is safe
        # ------------------------------------------------------------------
        model = build_model_from_config(config)
        logger.info("Model built successfully")

        optimizer = config.get("optimizer", "adam")
        loss = config.get("loss", "sparse_categorical_crossentropy")
        metrics = config.get("metrics", ["accuracy"])

        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

        epochs = config.get("epochs", 10)
        batch_size = config.get("batch_size", 32)

        # ------------------------------------------------------------------
        # Custom callback
        # ------------------------------------------------------------------
        class ProgressCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                loss_val = logs.get("loss", 0)

                if np.isnan(loss_val):
                    logger.error(f"NaN loss at epoch {epoch + 1}")
                    self.model.stop_training = True
                    training_jobs[job_id].update({
                        "status": "failed",
                        "error": (
                            f"Training produced NaN loss at epoch {epoch + 1}. "
                            "Common causes: "
                            "(1) Learning rate is too high — try optimizer='adam' with a lower lr, e.g. "
                            "tf.keras.optimizers.Adam(learning_rate=1e-4). "
                            "(2) x_train contains NaN/Inf — run np.nan_to_num(x_train). "
                            "(3) y_train labels are out of range for num_classes."
                        ),
                        "error_type": "NaNLoss",
                        "failed_at": datetime.now().isoformat(),
                    })
                    return

                progress = int((epoch + 1) / epochs * 100)
                safe_logs = {
                    k: float(v) if np.isfinite(v) else None
                    for k, v in logs.items()
                }
                training_jobs[job_id]["progress"] = progress
                training_jobs[job_id]["logs"] = safe_logs
                logger.info(f"Job {job_id}: Epoch {epoch + 1}/{epochs} — {safe_logs}")

        # ------------------------------------------------------------------
        # Train
        # ------------------------------------------------------------------
        validation_data = (x_val, y_val) if x_val is not None else None
        history = model.fit(
            x_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[ProgressCallback()],
            verbose=1,
        )

        if training_jobs[job_id]["status"] == "failed":
            return  # NaN detected — already marked failed

        # ------------------------------------------------------------------
        # Save model
        # ------------------------------------------------------------------
        model_path = MODEL_DIR / f"{job_id}_model.h5"
        model.save(model_path)
        logger.info(f"Model saved to {model_path}")

        final_metrics = {
            k: (float(v[-1]) if np.isfinite(v[-1]) else None)
            for k, v in history.history.items()
        }

        training_jobs[job_id].update({
            "status": "completed",
            "progress": 100,
            "completed_at": datetime.now().isoformat(),
            "final_metrics": final_metrics,
        })

    except Exception as e:
        tb = traceback.format_exc()
        error_msg = str(e)
        logger.error(f"Training failed for job {job_id}:\n{tb}")
        training_jobs[job_id].update({
            "status": "failed",
            "error": error_msg,
            "error_type": type(e).__name__,
            "traceback": tb,
            "failed_at": datetime.now().isoformat(),
            "diagnosis": (
                "Check the 'error' and 'traceback' fields above. "
                "No server access is needed — fix the issue on your end and resubmit."
            ),
        })

    finally:
        # Always clean up uploaded files
        data_path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Model building — never mutates the caller's config dict
# ---------------------------------------------------------------------------

def build_model_from_config(config: dict) -> keras.Model:
    """Build a Keras model from configuration."""
    if "architecture" in config:
        # Deep-copy the architecture so layer .pop('type') doesn't corrupt config
        import copy
        return build_custom_architecture(copy.deepcopy(config["architecture"]))

    input_shape = tuple(config.get("input_shape", [784]))
    num_classes = config.get("num_classes", 10)

    return keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def build_custom_architecture(architecture: list) -> keras.Model:
    """Build model from layer specifications (receives a deep copy — safe to mutate)."""
    layer_map = {
        "Dense": keras.layers.Dense,
        "Conv2D": keras.layers.Conv2D,
        "MaxPooling2D": keras.layers.MaxPooling2D,
        "Flatten": keras.layers.Flatten,
        "Dropout": keras.layers.Dropout,
        "BatchNormalization": keras.layers.BatchNormalization,
        "LSTM": keras.layers.LSTM,
        "GRU": keras.layers.GRU,
    }

    model = keras.Sequential()
    for i, layer_config in enumerate(architecture):
        layer_type = layer_config.pop("type")  # safe — we received a deep copy
        if layer_type not in layer_map:
            raise ValueError(
                f"architecture[{i}]: unknown layer type '{layer_type}'. "
                f"Supported: {sorted(layer_map.keys())}"
            )
        try:
            model.add(layer_map[layer_type](**layer_config))
        except TypeError as e:
            raise ValueError(
                f"architecture[{i}] ({layer_type}): invalid parameter — {e}. "
                "Check the Keras docs for this layer's valid arguments."
            )

    return model


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)