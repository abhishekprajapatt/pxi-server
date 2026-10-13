"""Run the local Prajapatt HTTP API with ``python -m api``."""

from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=os.environ.get("PRAJAPATT_API_HOST", "0.0.0.0"),
        port=int(
            os.environ.get(
                "PORT",
                os.environ.get("PRAJAPATT_API_PORT", "8000"),
            )
        ),
    )
