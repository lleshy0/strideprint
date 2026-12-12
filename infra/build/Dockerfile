FROM python:3.12-slim-trixie

RUN apt-get update
RUN apt-get install openjdk-21-jdk --yes

WORKDIR /strideprint
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./

# installs only outside dependencies, so this layer does not need to rerun when project code changes
RUN uv sync --frozen --no-dev --no-install-project  

COPY src/ src/
COPY scripts/ scripts/

# now install only project package, this is fast
RUN uv sync --frozen --no-dev  # installs strideprint package

ENV PATH="/strideprint/.venv/bin:$PATH"