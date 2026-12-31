FROM python:3.14-slim
WORKDIR /model
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY moments.py run.py run.sh check_gradients.py checksums.json ./
ENTRYPOINT ["bash", "run.sh"]
