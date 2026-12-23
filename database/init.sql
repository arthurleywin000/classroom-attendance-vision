-- PostgreSQL initialization executed on first Docker container startup.
-- Enables pgvector; schema tables and HNSW indexes are managed via Alembic migrations
-- (`cd backend && alembic upgrade head`).

CREATE EXTENSION IF NOT EXISTS vector;
