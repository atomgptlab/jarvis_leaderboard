FROM python:3.11.12-slim
WORKDIR /opt/thermal
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY thermal.py run.py run.sh ./
ENTRYPOINT ["sh", "run.sh"]
