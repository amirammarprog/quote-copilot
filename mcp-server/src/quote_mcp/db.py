"""Database schema (SQLAlchemy Core). Works on Postgres and SQLite."""

from __future__ import annotations

import os

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
)
from sqlalchemy.pool import StaticPool

DEFAULT_DATABASE_URL = "sqlite:///./quote_copilot.db"

metadata = MetaData()

materials = Table(
    "materials",
    metadata,
    Column("code", String(16), primary_key=True),
    Column("name", String(120), nullable=False),
    Column("family", String(16), nullable=False),
    Column("density_kg_m3", Float, nullable=False),
    Column("price_per_kg", Float, nullable=False),
    Column("cut_cost", Float, nullable=False),
    Column("shapes", JSON, nullable=False),
    Column("aliases", JSON, nullable=False),
    Column("datasheet", Text, nullable=False),
)

stock_pieces = Table(
    "stock_pieces",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("material_code", String(16), ForeignKey("materials.code"), nullable=False, index=True),
    Column("shape", String(8), nullable=False),
    Column("thickness_mm", Float),
    Column("width_mm", Float),
    Column("length_mm", Float, nullable=False),
    Column("diameter_mm", Float),
    Column("inner_diameter_mm", Float),
    Column("location", String(16), nullable=False),
    Column("status", String(16), nullable=False, default="available"),
)

quotes = Table(
    "quotes",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("number", String(20), nullable=False, unique=True),
    Column("customer_email", String(200), nullable=False, index=True),
    Column("customer_name", String(200)),
    Column("status", String(16), nullable=False, default="draft"),
    Column("currency", String(3), nullable=False, default="EUR"),
    Column("total", Float, nullable=False),
    Column("lines", JSON, nullable=False),
    Column("notes", Text),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)


def get_engine(url: str | None = None) -> Engine:
    url = url or os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    if url.startswith("sqlite") and ":memory:" in url:
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def create_schema(engine: Engine, *, reset: bool = False) -> None:
    if reset:
        metadata.drop_all(engine)
    metadata.create_all(engine)
