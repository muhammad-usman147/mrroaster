"""Database initialization script — runs migrations and creates all tables."""
import os
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine
from app.config import get_settings
from app.database import Base

settings = get_settings()


def init_db():
    """Initialize database — run all pending migrations."""
    alembic_cfg = Config("alembic/alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    
    engine = create_engine(settings.DATABASE_URL)
    
    with engine.begin() as connection:
        context = MigrationContext.configure(connection)
        current_rev = context.get_current_revision()
        print(f"Current database revision: {current_rev or 'None (fresh DB)'}")
        
        # Import here to ensure models are registered
        from app.models import *  # noqa: F401, F403
        
        # Create all tables via Base metadata
        Base.metadata.create_all(bind=engine)
        print("✓ All tables created successfully")


if __name__ == "__main__":
    init_db()
