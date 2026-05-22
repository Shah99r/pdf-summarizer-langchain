# Use an official Python runtime as the base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Set the working directory
WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements files if available, otherwise install in one go
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy all project files
COPY . /app

# Expose the default Chainlit port
EXPOSE 8000

# Set environment for Chainlit, can be overwritten in compose or runtime
ENV CHAINLIT_HOST=0.0.0.0
ENV CHAINLIT_PORT=8000

# Default command to run the Chainlit app
CMD ["chainlit", "run", "main.py", "-h", "0.0.0.0", "-p", "8000"]