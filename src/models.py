import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from src.data import RGB_IDX
from torchgeo.models import ResNet18_Weights as GeoResNet18_Weights
from torchgeo.models import resnet18 as geo_resnet18

NUM_CLASSES = 10
INIT_STRATEGIES = ["random_new", "mean_rgb_rescaled", "learned_1x1"]

def load_resnet18(pretrained):
    if pretrained:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model

def load_ssl4eo_resnet18():
    # ResNet-18 pretrained with MoCo on SSL4EO-S12, all 13 Sentinel-2 bands.
    # Expects inputs scaled by 1/10,000 in SSL4EO band order, not our z-scores.
    model = geo_resnet18(weights=GeoResNet18_Weights.SENTINEL2_ALL_MOCO) #torchGeo builder, creates 13-channel ResNet-18 and loads SSL4EO weights
    model.reset_classifier(NUM_CLASSES) #replace final layer with new 10-class one
    return model

def make_13_band_conv(old_conv, init_strategy):
    new_conv = nn.Conv2d(13, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        old_weight = old_conv.weight

        #band starts as the average rgb filter
        if init_strategy == "mean_rgb_rescaled":
            mean_filter = old_weight.mean(dim=1)
            for band in range(13):
                new_conv.weight[:, band] = mean_filter
        for rgb_channel in range(3):
            band = RGB_IDX[rgb_channel]
            new_conv.weight[:, band] = old_weight[:, rgb_channel]

        #13 inputs so scale down to keep the output size similar
        if init_strategy == "mean_rgb_rescaled":
            new_conv.weight *= 3 / 13

    return new_conv

def make_4_band_conv(old_conv, init_strategy):
    # RGB+NIR input order is B04, B03, B02, B08 (red, green, blue, NIR).
    # Same rules as make_13_band_conv, so the two are comparable.
    new_conv = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        old_weight = old_conv.weight
        if init_strategy == "mean_rgb_rescaled":
            new_conv.weight[:, 3] = old_weight.mean(dim=1)
        new_conv.weight[:, :3] = old_weight
        if init_strategy == "mean_rgb_rescaled":
            new_conv.weight *= 3 / 4
    return new_conv

class BandMixerResNet(nn.Module):
    def __init__(self, resnet, in_channels=13, rgb_positions=RGB_IDX):
        super().__init__()
        self.mixer = nn.Conv2d(in_channels, 3, kernel_size=1, bias=False)
        self.resnet = resnet

        #start by just picking b4, b3, b2 so it begins like the rgb model
        with torch.no_grad():
            self.mixer.weight.zero_()
            for rgb_channel in range(3):
                band = rgb_positions[rgb_channel]
                self.mixer.weight[rgb_channel, band, 0, 0] = 1.0

    def forward(self, x):
        x = self.mixer(x)
        return self.resnet(x)

def build_model(in_channels, init_strategy=None, pretrained=True):
    if in_channels not in (3, 4, 13):
        raise ValueError(f"in_channels must be 3, 4 or 13, got {in_channels}")

    # SSL4EO: first layer already pretrained on all 13 bands, so no init strategy
    if pretrained == "ssl4eo":
        if in_channels != 13:
            raise ValueError("ssl4eo weights need in_channels=13") #ssl4eo weights only exist for 13 bands
        if init_strategy is not None:
            raise ValueError("init_strategy does not apply to ssl4eo weights") #init strategiers are about adapting RBG first layer (ssl4eo doesn't need)
        return load_ssl4eo_resnet18()

    model = load_resnet18(pretrained) #run after SSL4EO check to avoid quietly loading ImageNet weights

    #rgb: the pretrained model already takes 3 channels
    if in_channels == 3:
        return model

    #4 or 13 bands from scratch: new random first layer
    if not pretrained:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return model
    if init_strategy not in INIT_STRATEGIES:
        raise ValueError(f"init_strategy must be one of {INIT_STRATEGIES}, got {init_strategy}")

    #4 bands (RGB+NIR): RGB filters stay in the first 3 channels
    if in_channels == 4:
        if init_strategy == "learned_1x1":
            return BandMixerResNet(model, in_channels=4, rgb_positions=[0, 1, 2])
        model.conv1 = make_4_band_conv(model.conv1, init_strategy)
        return model
    if init_strategy == "learned_1x1":
        return BandMixerResNet(model)
    model.conv1 = make_13_band_conv(model.conv1, init_strategy)
    return model

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
