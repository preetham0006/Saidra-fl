
import os
import json
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


# Load processed datasets
def load_data():

    with open(os.path.join(DATA_DIR, "X_train.json"), "r") as f:
        X_train = np.array(json.load(f), dtype=np.float64)

    with open(os.path.join(DATA_DIR, "X_test.json"), "r") as f:
        X_test = np.array(json.load(f), dtype=np.float64)

    with open(os.path.join(DATA_DIR, "y_train.json"), "r") as f:
        y_train = np.array(json.load(f), dtype=np.int64)

    with open(os.path.join(DATA_DIR, "y_test.json"), "r") as f:
        y_test = np.array(json.load(f), dtype=np.int64)

    with open(os.path.join(DATA_DIR, "label_encoder.json"), "r") as f:
        label_classes = json.load(f)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(label_classes)

    return X_train, X_test, y_train, y_test, label_encoder


# Non-IID client distribution
def create_client_data(X_train, y_train, label_encoder):

    client_crop_assignments = {
        0: ['rice', 'maize', 'cotton', 'jute', 'apple', 'grapes', 'watermelon'],

        1: ['coffee', 'coconut', 'banana', 'mango',
            'papaya', 'orange', 'pomegranate'],

        2: ['chickpea', 'lentil', 'blackgram', 'kidneybeans',
            'mungbean', 'pigeonpeas', 'mothbeans', 'muskmelon']
    }

    clients = {}

    for client_id, crops in client_crop_assignments.items():

        crop_ids = label_encoder.transform(crops)

        indices = np.where(np.isin(y_train, crop_ids))[0]

        clients[client_id] = {
            "X": X_train[indices],
            "y": y_train[indices]
        }

        print(
            f"Client {client_id + 1}: "
            f"{len(indices)} records, {len(crops)} crop classes"
        )

    return clients


# Convert model parameters to NumPy arrays
def get_parameters(model):

    return [
        value.cpu().numpy().copy()
        for value in model.state_dict().values()
    ]


# Load NumPy parameters into the model
def set_parameters(model, parameters):

    state_dict = model.state_dict()

    new_state_dict = {
        key: torch.tensor(
            value,
            dtype=state_dict[key].dtype
        )
        for key, value in zip(state_dict.keys(), parameters)
    }

    model.load_state_dict(new_state_dict)
