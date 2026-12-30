FROM python:3.11.12-slim
WORKDIR /opt/kmesh
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY features.py network.py kmodel.py run.py run.sh ./
ENTRYPOINT ["sh","run.sh"]
