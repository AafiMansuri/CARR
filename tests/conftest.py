"""Tests never send traces, even with LANGSMITH_TRACING=true in .env (load_dotenv does not
override variables that are already set). test_tracing.py enables tracing explicitly,
against a capturing fake client."""

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGCHAIN_TRACING_V2", None)
