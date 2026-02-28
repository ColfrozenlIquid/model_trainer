# test_training.py
from raspberry_pi_client import TrainingClient
import numpy as np

# Configuration
SERVER_URL = "http://localhost:8000"
TOKEN = "6951a0f981c66c1c0e4a20426d32c42e460adee9fc804ad00d237caafbfb13c8"

# Create some dummy data (simulating MNIST-like data)
x_train = np.random.rand(1000, 28, 28, 1).astype('float32')
y_train = np.random.randint(0, 10, 1000)
x_val = np.random.rand(200, 28, 28, 1).astype('float32')
y_val = np.random.randint(0, 10, 200)

# Save as NPZ
np.savez('test_data.npz', 
         x_train=x_train, y_train=y_train,
         x_val=x_val, y_val=y_val)

# Training configuration
config = {
    "architecture": [
        {"type": "Flatten"},
        {"type": "Dense", "units": 128, "activation": "relu"},
        {"type": "Dropout", "rate": 0.2},
        {"type": "Dense", "units": 10, "activation": "softmax"}
    ],
    "epochs": 5,
    "batch_size": 32,
    "optimizer": "adam",
    "loss": "sparse_categorical_crossentropy",
    "metrics": ["accuracy"]
}

# Create client and submit job
client = TrainingClient(SERVER_URL, TOKEN)
print("Submitting training job...")
job_id = client.submit_training('test_data.npz', config)
print(f"Job ID: {job_id}")

# Wait for completion
if client.wait_for_completion(job_id):
    client.download_model(job_id, 'trained_model.h5')
    print("✓ Training complete! Model saved as trained_model.h5")