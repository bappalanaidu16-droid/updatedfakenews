# Use the official lightweight Python image.
FROM python:3.9-slim

# Allow log messages to immediately appear
ENV PYTHONUNBUFFERED=True

# Set the working directory
WORKDIR /app

# Copy local code to the container image.
COPY . .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run the web service on container startup using Gunicorn
# Hugging Face Spaces requires the app to listen on port 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
