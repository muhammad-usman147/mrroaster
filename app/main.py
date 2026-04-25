"""
FastAPI application setup and configuration.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import roasts_router, predictions_router, models_router

# Initialize FastAPI app
app = FastAPI(
    title="Mr Roaster ML Backend",
    description="Coffee roasting ML pipeline API - Predictions and analysis",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for React UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: specify React UI domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(roasts_router.router, prefix="/api/roasts", tags=["Roasts"])
app.include_router(predictions_router.router, prefix="/api/predictions", tags=["Predictions"])
app.include_router(models_router.router, prefix="/api/models", tags=["Models"])


@app.get("/", tags=["Health"])
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Mr Roaster ML Backend",
        "version": "0.1.0"
    }


@app.get("/api/info", tags=["Info"])
def api_info():
    """Get API information and available endpoints."""
    return {
        "name": "Mr Roaster ML Backend",
        "version": "0.1.0",
        "endpoints": {
            "roasts": "/api/roasts",
            "predictions": "/api/predictions",
            "models": "/api/models",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
