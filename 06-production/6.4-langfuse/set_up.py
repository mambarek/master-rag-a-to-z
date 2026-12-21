"""New in 6.4: sets up Langfuse once. Writes langfuse.env with random values for all
passwords and keys, and adds three values for our code to the .env.

  uv run python set_up.py
"""
import secrets
from pathlib import Path

HERE = Path(__file__).parent
LANGFUSE_ENV = HERE / "langfuse.env"  # for the containers, not in the repository
COURSE_ENV = HERE.parents[1] / ".env"  # for our code


def random_value():
    return secrets.token_urlsafe(24)


def main():
    if LANGFUSE_ENV.exists():
        # SALT and ENCRYPTION_KEY protect the keys in the database; new values no longer
        # match the volumes. To start over: docker compose down -v, delete the file.
        raise SystemExit("langfuse.env already exists, nothing changed.")
    pg, minio, redis = random_value(), random_value(), random_value()
    public, secret = f"pk-lf-{secrets.token_hex(16)}", f"sk-lf-{secrets.token_hex(16)}"
    values = {
        # Langfuse itself
        "SALT": random_value(),
        "ENCRYPTION_KEY": secrets.token_hex(32),  # exactly 64 hex characters
        "NEXTAUTH_SECRET": random_value(),
        # the databases and storage behind it
        "POSTGRES_USER": "postgres",
        "POSTGRES_PASSWORD": pg,
        "POSTGRES_DB": "postgres",
        "DATABASE_URL": f"postgresql://postgres:{pg}@postgres:5432/postgres",
        "CLICKHOUSE_USER": "clickhouse",
        "CLICKHOUSE_PASSWORD": random_value(),
        "MINIO_ROOT_USER": "minio",
        "MINIO_ROOT_PASSWORD": minio,
        "REDIS_AUTH": redis,
        "LANGFUSE_AI_GATEWAY_REDIS_AUTH": redis,
        # created at the first start: organisation, project with keys, one user
        "LANGFUSE_INIT_ORG_ID": "course",
        "LANGFUSE_INIT_ORG_NAME": "Course",
        "LANGFUSE_INIT_PROJECT_ID": "master-rag-a-to-z",
        "LANGFUSE_INIT_PROJECT_NAME": "RAG from A to Z",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": public,
        "LANGFUSE_INIT_PROJECT_SECRET_KEY": secret,
        "LANGFUSE_INIT_USER_EMAIL": "course@example.com",
        "LANGFUSE_INIT_USER_NAME": "Course",
        "LANGFUSE_INIT_USER_PASSWORD": random_value(),
    }
    for kind in ("EVENT_UPLOAD", "MEDIA_UPLOAD", "BATCH_EXPORT"):  # access to MinIO
        values[f"LANGFUSE_S3_{kind}_ACCESS_KEY_ID"] = "minio"
        values[f"LANGFUSE_S3_{kind}_SECRET_ACCESS_KEY"] = minio
    text = "".join(f"{name}={value}\n" for name, value in values.items())
    LANGFUSE_ENV.write_text(text, encoding="utf-8")
    print(f"Written: {LANGFUSE_ENV.name}")

    before = COURSE_ENV.read_text(encoding="utf-8") if COURSE_ENV.exists() else ""
    lines = [line for line in before.splitlines() if not line.startswith("LANGFUSE_")]
    lines += [f"LANGFUSE_PUBLIC_KEY={public}", f"LANGFUSE_SECRET_KEY={secret}",
              "LANGFUSE_BASE_URL=http://localhost:3000"]
    COURSE_ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("In .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL")
    print("Sign in: http://localhost:3000 with course@example.com,")
    print(f"the password is in {LANGFUSE_ENV.name} under LANGFUSE_INIT_USER_PASSWORD")


if __name__ == "__main__":
    main()
