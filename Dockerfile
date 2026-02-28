FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04

# Install Python and pip
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install TensorFlow and dependencies
RUN pip3 install --no-cache-dir \
    tensorflow[and-cuda]==2.18.0 \
    fastapi==0.104.1 \
    uvicorn[standard]==0.24.0 \
    python-multipart==0.0.6

# Create directories
RUN mkdir -p /app /models /tmp/uploads

# Copy application
COPY training_server.py /app/

WORKDIR /app

# Run as non-root user for security
RUN useradd -m -u 1000 trainer && \
    chown -R trainer:trainer /app /models /tmp/uploads
USER trainer

# Expose port
EXPOSE 8000

# Run the application
CMD ["python3", "training_server.py"]