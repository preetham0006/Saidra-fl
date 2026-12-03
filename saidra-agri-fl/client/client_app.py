import torch
import torch.nn as nn
import torch.optim as optim
 
from torch.utils.data import DataLoader, TensorDataset
 
from flwr.app import (
    Context,
    Message,
    ArrayRecord,
    MetricRecord,
    RecordDict
)
 
from flwr.clientapp import ClientApp
 
from common.model import CropRecommendationNN
from common.utils import load_data, create_client_data
 
 
LOCAL_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MU = 0.1
 
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
 
 
def train_model(
    model,
    trainloader,
    local_epochs,
    learning_rate,
    global_parameters,
    mu
):
 
    model.train()
 
    criterion = nn.CrossEntropyLoss()
 
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )
 
    global_parameters = [
        parameter.detach().clone().to(device)
        for parameter in global_parameters
    ]
 
    total_loss = 0.0
 
    for epoch in range(local_epochs):
 
        epoch_loss = 0.0
 
        for inputs, targets in trainloader:
 
            inputs = inputs.to(device)
            targets = targets.to(device)
 
            optimizer.zero_grad()
 
            outputs = model(inputs)
 
            classification_loss = criterion(outputs, targets)
 
            proximal_term = 0.0
 
            for local_parameter, global_parameter in zip(
                model.parameters(),
                global_parameters
            ):
                proximal_term += torch.sum(
                    (local_parameter - global_parameter) ** 2
                )
 
            loss = classification_loss + (mu / 2) * proximal_term
 
            loss.backward()
 
            optimizer.step()
 
            epoch_loss += loss.item()
 
        total_loss += epoch_loss / len(trainloader)
 
    return total_loss / local_epochs
 
 
app = ClientApp()
 
 
@app.train()
def train(msg: Message, context: Context):
 
    partition_id = int(
        context.node_config["partition-id"]
    )
 
    local_epochs = context.run_config["local-epochs"]
 
    batch_size = context.run_config["batch-size"]
 
    learning_rate = msg.content["config"]["lr"]
 
    print(f"Training Client {partition_id + 1}")
 
    X_train, X_test, y_train, y_test, label_encoder = load_data()
 
    clients = create_client_data(
        X_train,
        y_train,
        label_encoder
    )
 
    client_data = clients[partition_id]
 
    X = torch.tensor(
        client_data["X"],
        dtype=torch.float32
    )
 
    y = torch.tensor(
        client_data["y"],
        dtype=torch.long
    )
 
    dataset = TensorDataset(X, y)
 
    trainloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )
 
    model = CropRecommendationNN().to(device)
 
    global_state = msg.content["arrays"].to_torch_state_dict()
 
    model.load_state_dict(global_state)
 
    global_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]
 
    loss = train_model(
        model,
        trainloader,
        local_epochs,
        learning_rate,
        global_parameters,
        MU
    )
 
    model_record = ArrayRecord(
        model.state_dict()
    )
 
    metrics = MetricRecord({
        "train_loss": float(loss),
        "num-examples": len(dataset)
    })
 
    content = RecordDict({
        "arrays": model_record,
        "metrics": metrics
    })
 
    return Message(
        content=content,
        reply_to=msg
    )