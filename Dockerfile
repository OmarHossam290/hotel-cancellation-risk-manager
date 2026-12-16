# Bonus: container for the Streamlit app (reproducible launch).
# Build:  docker build -t hotel-risk .
# Run:    docker run -p 8501:8501 hotel-risk
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY models ./models
COPY data/sample_batch.csv ./data/sample_batch.csv
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
