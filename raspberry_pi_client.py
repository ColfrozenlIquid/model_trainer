"""
Client script for Raspberry Pi to submit training jobs
"""
import requests
import numpy as np
import json
import time
from pathlib import Path

class TrainingClient:
    def __init__(self, server_url: str, token: str):
        self.server_url = server_url.rstrip('/')
        self.token = token
        self.headers = {"Authorization": f"Bearer {token}"}
    
    def check_server(self):
        """Check if server is online and GPU is available"""
        response = requests.get(f"{self.server_url}/", headers=self.headers)
        return response.json()
    
    def submit_training(self, data_path: str, config: dict):
        """
        Submit a training job
        
        Args:
            data_path: Path to NPZ file with training data
            config: Dictionary with training configuration
        """
        # Prepare files
        with open(data_path, 'rb') as f:
            training_data = f.read()
        
        config_json = json.dumps(config).encode()
        
        files = {
            'training_data': ('data.npz', training_data, 'application/octet-stream'),
            'config': ('config.json', config_json, 'application/json')
        }
        
        response = requests.post(
            f"{self.server_url}/train",
            files=files,
            headers=self.headers
        )
        response.raise_for_status()
        
        return response.json()['job_id']
    
    def get_status(self, job_id: str):
        """Check training job status"""
        response = requests.get(
            f"{self.server_url}/status/{job_id}",
            headers=self.headers
        )
        response.raise_for_status()
        return response.json()
    
    def wait_for_completion(self, job_id: str, poll_interval: int = 5):
        """Wait for training to complete and show progress"""
        print(f"Waiting for job {job_id} to complete...")
        
        while True:
            status = self.get_status(job_id)
            
            if status['status'] == 'completed':
                print(f"\n✓ Training completed!")
                print(f"Final metrics: {status.get('final_metrics', {})}")
                return True
            elif status['status'] == 'failed':
                print(f"\n✗ Training failed: {status.get('error')}")
                return False
            else:
                progress = status.get('progress', 0)
                print(f"\rProgress: {progress}%", end='', flush=True)
            
            time.sleep(poll_interval)
    
    def download_model(self, job_id: str, save_path: str):
        """Download trained model"""
        response = requests.get(
            f"{self.server_url}/download/{job_id}",
            headers=self.headers,
            stream=True
        )
        response.raise_for_status()
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Model saved to {save_path}")


# Example usage
if __name__ == "__main__":
    # Configuration
    SERVER_URL = "http://localhost:8000"  # Replace with your GPU machine's IP
    TOKEN = "6951a0f981c66c1c0e4a20426d32c42e460adee9fc804ad00d237caafbfb13c8"
    
    # Create client
    client = TrainingClient(SERVER_URL, TOKEN)
    
    # Check server
    server_info = client.check_server()
    print(f"Server status: {server_info}")
    
    # Example: Prepare training data (replace with your actual data)
    # x_train, y_train = your_data_here
    # x_val, y_val = your_validation_data_here
    
    # Save as NPZ
    # np.savez('training_data.npz', 
    #          x_train=x_train, y_train=y_train,
    #          x_val=x_val, y_val=y_val)
    
    # Training configuration
    config = {
        "input_shape": [784],  # Adjust to your data
        "num_classes": 10,
        "epochs": 20,
        "batch_size": 128,
        "optimizer": "adam",
        "loss": "sparse_categorical_crossentropy",
        "metrics": ["accuracy"]
    }
    
    # Or with custom architecture:
    # config = {
    #     "architecture": [
    #         {"type": "Dense", "units": 128, "activation": "relu"},
    #         {"type": "Dropout", "rate": 0.2},
    #         {"type": "Dense", "units": 64, "activation": "relu"},
    #         {"type": "Dense", "units": 10, "activation": "softmax"}
    #     ],
    #     "epochs": 20,
    #     "batch_size": 128,
    #     "optimizer": "adam",
    #     "loss": "sparse_categorical_crossentropy"
    # }
    
    # Submit training
    # job_id = client.submit_training('training_data.npz', config)
    # print(f"Training job submitted: {job_id}")
    
    # Wait for completion
    # if client.wait_for_completion(job_id):
    #     client.download_model(job_id, 'trained_model.h5')