FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY run.py stack.py run.sh weights.json test.csv.gz val.csv.gz ./
ENTRYPOINT ["bash", "run.sh", "--benchmarks", "/benchmarks", "--out", "/output"]
