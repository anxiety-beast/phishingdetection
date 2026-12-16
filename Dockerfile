FROM python:3.12-slim
WORKDIR /srv
COPY app ./app
ENV HOST=0.0.0.0 PORT=8080 PYTHONUNBUFFERED=1
RUN python -m compileall -q app && useradd --create-home appuser
USER appuser
EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).close()"
CMD ["python", "-m", "app.server"]
