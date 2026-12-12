"""CPU-only inference from the original SB3 PPO policy weights."""
import io
import zipfile
import torch
from torch.nn.functional import linear

def load_policy(path):
    with zipfile.ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)

@torch.inference_mode()
def predict(weights, observations):
    x = torch.as_tensor(observations, dtype=torch.float32)
    for i in (0, 2):
        prefix = f"mlp_extractor.policy_net.{i}"
        x = torch.tanh(linear(x, weights[prefix+".weight"], weights[prefix+".bias"]))
    logits = linear(x, weights["action_net.weight"], weights["action_net.bias"])
    return logits.argmax(dim=-1).numpy(), logits.softmax(dim=-1).numpy()
