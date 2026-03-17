import flwr as fl
from task import get_model, load_data, train
from client_app import client_fn
from server_app import server_fn

# This is the 2026 way to run a local simulation without CLI headaches
if __name__ == "__main__":
    print("🚀 Starting BloodMNIST Federated Learning Simulation...")
    
    # Run the simulation
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=3, # 3 Hospitals
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=fl.server.strategy.FedAvg(
            fraction_fit=1.0,
            min_fit_clients=2,
            min_available_clients=2,
        ),
    )