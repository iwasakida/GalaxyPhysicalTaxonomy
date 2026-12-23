import torch
from torch import nn
from torch.nn import functional as F


class GalaxyEncoder(nn.Module):
    def __init__(self, common, private, width):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 12, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(24 * 4 * 4, 48), nn.GELU(), nn.Linear(48, common + private),
        )
        self.mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, common + private))
        self.image_decoder = nn.Sequential(nn.Linear(common + private, 96), nn.GELU(),
                                           nn.Linear(96, 3 * width * width), nn.Unflatten(1, (3, width, width)))
        self.spec_decoder = nn.Sequential(nn.Linear(common + private, 32), nn.GELU(), nn.Linear(32, 6))
        self.common = common

    def image_coordinates(self, image, mask):
        latent = self.cnn(torch.cat((image * mask, mask.to(image.dtype)), dim=1))
        return latent[:, :self.common], latent[:, self.common:]

    def spec_coordinates(self, spectrum):
        latent = self.mlp(spectrum)
        return latent[:, :self.common], latent[:, self.common:]

    def forward(self, image, mask, spectrum):
        ci, ui = self.image_coordinates(image, mask)
        cs, us = self.spec_coordinates(spectrum)
        return ci, ui, cs, us


def normalized(x):
    return F.normalize(x, dim=1)


def covariance(x, y):
    return (x - x.mean(0)).T @ (y - y.mean(0)) / max(len(x) - 1, 1)


def loss_terms(model, image, mask, spectrum, temperature):
    ci, ui, cs, us = model(image, mask, spectrum)
    similarity = normalized(ci) @ normalized(cs).T / temperature
    identity = torch.arange(len(image), device=image.device)
    contrastive = (F.cross_entropy(similarity, identity) + F.cross_entropy(similarity.T, identity)) / 2
    im_recon = model.image_decoder(torch.cat((ci, ui), dim=1))
    sp_recon = model.spec_decoder(torch.cat((cs, us), dim=1))
    image_mse = ((im_recon - image).square() * mask).sum() / mask.sum().clamp_min(1)
    spec_mse = F.mse_loss(sp_recon, spectrum)
    decorrelate = covariance(ci, ui).square().sum() + covariance(cs, us).square().sum()
    return torch.stack((contrastive, image_mse, spec_mse, decorrelate))
