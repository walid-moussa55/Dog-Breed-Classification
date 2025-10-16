
import torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms
import pickle

class BreedClassifierResnet101(nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT).eval()
        self.resnet = nn.Sequential(*list(model.children())[:-1])
        for parameter in self.resnet.parameters():
            parameter.requires_grad_(False)
        num_ftrs = model.fc.in_features
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 143)
        )
        self.transform_image = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.dog_breed_dict = None
    def prepare_image(self, image):
        return self.transform_image(image)
    def load_out_label_dict(self, file_path):
        try:
            with open(file_path, 'rb') as f:
                self.dog_breed_dict = pickle.load(f)
        except FileNotFoundError:
            print(f"Error: The file '{file_path}' was not found.")
    def load_model(self, model_path, device='cpu'):
        state_dict = torch.load(model_path, map_location=device)
        self.load_state_dict(state_dict)
    def get_breed_label(self, x):
        return [key for key, value in self.dog_breed_dict.items() if value==x][0]
    def forward(self, x):
        x = self.resnet(x)
        x = self.net(x)
        return x.argmax(1)
