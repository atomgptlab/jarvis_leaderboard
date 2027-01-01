FROM python:3.11.12-slim
WORKDIR /opt/sitebulk
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY features.py model.py run.py run.sh ./
ENTRYPOINT ["sh","run.sh"]
