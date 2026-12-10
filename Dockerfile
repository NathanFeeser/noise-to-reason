# Noise to Reason as a hosted, read-only guide (Hugging Face Spaces, Docker SDK, or any container host).
# The tiny model runs on the CPU, so no GPU is needed.
#
#   docker build -t noise-to-reason .
#   docker run --rm -p 7860:7860 noise-to-reason    # then open http://localhost:7860
FROM python:3.12-slim

# Spaces run the container as user 1000; give it a home and own the app folder
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch (the default Linux wheel pulls in ~2 GB of CUDA libraries we don't need)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.10.*" \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29" numpy

COPY --chown=user llm ./llm
COPY --chown=user web ./web
COPY --chown=user runs/default ./runs/default

USER user
ENV ATLAS_PUBLIC=1 \
    PORT=7860 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "-m", "llm.server", "--host", "0.0.0.0", "--no-browser"]
