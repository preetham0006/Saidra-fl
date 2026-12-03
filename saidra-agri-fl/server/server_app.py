import os
import torch
 
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
 
from common.model import CropRecommendationNN
 
 
app = ServerApp()
 
 
@app.main()
def main(grid: Grid, context: Context):
 
    print("\nStarting SAIDRA-Agri Federated Learning Server")
 
    num_rounds = context.run_config["num-server-rounds"]
    learning_rate = context.run_config["learning-rate"]
 
    global_model = CropRecommendationNN(
        input_size=26,
        num_classes=22
    )
 
    initial_arrays = ArrayRecord(
        global_model.state_dict()
    )
 
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=3,
        min_available_nodes=3
    )
 
    print("\nFederated Learning Configuration")
    print("--------------------------------")
    print("Number of clients: 3")
    print("Communication rounds:", num_rounds)
    print("Learning rate:", learning_rate)
    print("Aggregation algorithm: FedAvg")
    print("Local optimization: FedProx")
    print("Proximal coefficient (mu): 0.1")
 
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({
            "lr": learning_rate
        }),
        num_rounds=num_rounds
    )
 
    project_dir = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
 
    results_dir = os.path.join(
        project_dir,
        "results",
        "fedprox"
    )
 
    os.makedirs(results_dir, exist_ok=True)
 
    model_path = os.path.join(
        results_dir,
        "flower_fedprox_model.pt"
    )
 
    torch.save(
        result.arrays.to_torch_state_dict(),
        model_path
    )
 
    print("\nFedProx training completed!")
    print("Global model saved at:", model_path)
 
 
if __name__ == "__main__":
    main