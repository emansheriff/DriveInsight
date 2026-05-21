import torch
import torch.nn as nn
from safetensors.torch import load_file

class BADASModel(nn.Module):

    def __init__(self):
        super().__init__()

        try:
            self.backbone = torch.hub.load(
                'pytorch/vision:v0.10.0',
                'resnet18',
                pretrained=True
            )
        except Exception as e:
            print(f"[DriveInsight] Failed to load from hub: {e}. Using offline mode.")
            from torchvision.models import resnet18
            self.backbone = resnet18(pretrained=False)

        self.backbone.fc = nn.Linear(512, 1)

    def forward(self, x):
        return self.backbone(x)

    @classmethod
    def from_pretrained(cls, weights_path):
        model = cls()

        state_dict = load_file(weights_path)

        model.load_state_dict(state_dict, strict=False)

        return model