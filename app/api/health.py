from fastapi import APIRouter

router = APIRouter(
    tags=["Health"],
)


@router.get("/health")
def health_check():
    """Check whether the application is running."""

    return {
        "status": "healthy",
        "service": "AI GP Receptionist",
    }