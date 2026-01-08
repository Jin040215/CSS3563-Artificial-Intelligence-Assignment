import torch.nn as nn
from torchvision import models

class SkinCancerModel(nn.Module):
    def __init__(self, model_name, num_classes):
        super(SkinCancerModel, self).__init__()
        self.model_name = model_name
        
        # Initialize the specific architecture based on the name
        if model_name == "resnet18":
            self.network = models.resnet18(pretrained=True)
            num_ftrs = self.network.fc.in_features
            self.network.fc = nn.Linear(num_ftrs, num_classes)
            
        elif model_name == "resnet50":
            self.network = models.resnet50(pretrained=True)
            num_ftrs = self.network.fc.in_features
            self.network.fc = nn.Linear(num_ftrs, num_classes)
            
        elif model_name == "resnet101":
            self.network = models.resnet101(pretrained=True)
            num_ftrs = self.network.fc.in_features
            self.network.fc = nn.Linear(num_ftrs, num_classes)

        elif model_name == "alexnet":
            self.network = models.alexnet(pretrained=True)
            num_ftrs = self.network.classifier[6].in_features
            self.network.classifier[6] = nn.Linear(num_ftrs, num_classes)

        elif model_name == "vgg16":
            self.network = models.vgg16(pretrained=True)
            num_ftrs = self.network.classifier[6].in_features
            self.network.classifier[6] = nn.Linear(num_ftrs, num_classes)
            
        elif model_name == "vgg19":
            self.network = models.vgg19(pretrained=True)
            num_ftrs = self.network.classifier[6].in_features
            self.network.classifier[6] = nn.Linear(num_ftrs, num_classes)

        elif model_name == "densenet169":
            self.network = models.densenet169(pretrained=True)
            num_ftrs = self.network.classifier.in_features
            self.network.classifier = nn.Linear(num_ftrs, num_classes)

        elif model_name == "googlenet":
            # Aux_logits=True is required for training, handled inside forward if needed
            self.network = models.googlenet(pretrained=True, aux_logits=True)
            num_ftrs = self.network.fc.in_features
            self.network.fc = nn.Linear(num_ftrs, num_classes)
            # Handle Aux layers for GoogleNet
            self.network.aux1.fc2 = nn.Linear(self.network.aux1.fc2.in_features, num_classes)
            self.network.aux2.fc2 = nn.Linear(self.network.aux2.fc2.in_features, num_classes)

        elif model_name == "mobilenet_v2":
            self.network = models.mobilenet_v2(pretrained=True)
            self.network.classifier[1] = nn.Linear(self.network.last_channel, num_classes)
            
        elif model_name == "mobilenet_v3_small":
            self.network = models.mobilenet_v3_small(pretrained=True)
            num_ftrs = self.network.classifier[3].in_features
            self.network.classifier[3] = nn.Linear(num_ftrs, num_classes)
            
        elif model_name == "mobilenet_v3_large":
            self.network = models.mobilenet_v3_large(pretrained=True)
            num_ftrs = self.network.classifier[3].in_features
            self.network.classifier[3] = nn.Linear(num_ftrs, num_classes)

        else:
            raise ValueError(f"Model {model_name} not supported.")

    def forward(self, x):
        # We simply pass the input through the loaded network
        return self.network(x)