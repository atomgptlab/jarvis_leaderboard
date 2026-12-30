FROM python:3.11.12-slim
WORKDIR /opt/formula
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY energy.py run.py run.sh ./
ENTRYPOINT ["sh", "run.sh"]
