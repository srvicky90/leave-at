# Project instructions

- This is a Python 3.12 FastAPI backend using psycopg with Neon Postgres. `neon.ts` configures Neon services.
- Root modules: `main.py` (API and Neon Auth), `db.py` (database connection), `trainer.py` (route models), and `schema.sql` (database tables).
- Keep changes focused. Parameterize SQL values; never interpolate user input or expose environment secrets.
- Derive user identity only from verified Neon Auth bearer tokens, and scope user data queries to that identity.
- Keep `schema.sql` consistent with database changes. Validate Python changes with `.venv/bin/python -m py_compile` and focused checks.
