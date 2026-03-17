import flwr as fl
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from task import get_model, load_data, train
import torch

class BloodClient(NumPyClient):
    def __init__(self, model, trainloader):
        self.model = model
        self.trainloader = trainloader

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, config):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
        train(self.model, self.trainloader, epochs=1)
        return self.get_parameters(config={}), len(self.trainloader), {}

def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    model = get_model()
    trainloader = load_data(partition_id)
    return BloodClient(model, trainloader).to_client()

app = ClientApp(client_fn=client_fn)