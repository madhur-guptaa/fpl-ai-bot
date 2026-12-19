FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data
WORKDIR /app
COPY collector.py healthcheck.py ./
VOLUME /data
CMD ["python", "collector.py", "run"]
