# The phone version's speech server, for a Hugging Face Space (Docker) or any container host.
# Set the STRIDE_KEY secret on the host; the phone page sends it with each recording.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# A tag or commit of github.com/ojaskothari/stride; pin it so a rebuild is reproducible.
ARG STRIDE_REF=main
RUN pip install --no-cache-dir --user \
    "stride[audio,server] @ git+https://github.com/ojaskothari/stride@${STRIDE_REF}"

# Download the fine-tuned model now, so the first command doesn't wait for it.
RUN python -c "from stride.stt.models import resolve_model; \
from stride.config import Config; c = Config().stt; \
m, _, note = resolve_model(c.model, c.allow_blank, c.fallback_model); \
assert note is None, note; print('model ready:', m)"

EXPOSE 7860
CMD ["uvicorn", "--factory", "stride.server:from_env", "--host", "0.0.0.0", "--port", "7860"]
