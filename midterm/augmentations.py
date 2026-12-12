import math
import torch
import torch.nn.functional as F
from torchvision.transforms import v2


# mean and std of each color channel, measured on our 90k training images
TINY_MEAN = (0.4803, 0.4482, 0.3976)
TINY_STD = (0.2765, 0.2689, 0.2816)
# the same for CIFAR-100 (the transfer dataset), measured on its 45k training images after the resize to 64x64
CIFAR_MEAN = (0.5079, 0.4860, 0.4410)
CIFAR_STD = (0.2621, 0.2516, 0.2719)


# The augmentations a SimCLR view can use. config.AUGMENTATIONS picks some of them.
# They are always applied in this order, whatever the order in the config.
AUGMENTATION_NAMES = ("crop", "flip", "color", "gray", "blur")


class SimCLRAugment:
    """One random SimCLR view of every image in a batch. It runs on the GPU.

    names: which augmentations to use, for example ("crop", "color").
    Every image gets its own random parameters, as in torchvision, but the whole
    batch is processed at once. Calling it twice on a batch gives the two views.

    The settings follow the SimCLR paper: crop 8%-100% of the image, color jitter
    (0.8, 0.8, 0.8, 0.2) for 80% of the images, grayscale for 20%, blur for 50%.
    """

    def __init__(self, names, mean, std):
        unknown = set(names) - set(AUGMENTATION_NAMES)
        if unknown:
            raise ValueError(f"Unknown augmentations {sorted(unknown)}. Use {AUGMENTATION_NAMES}.")
        self.names = names
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):
        x = x.float() / 255  # uint8 [B, 3, 64, 64] -> float in 0..1
        if "crop" in self.names:
            x = random_resized_crop(x)
        if "flip" in self.names:
            x = apply_to_some(x, x.flip(3), p=0.5)
        if "color" in self.names:
            x = apply_to_some(x, color_jitter(x), p=0.8)
        if "gray" in self.names:
            x = apply_to_some(x, grayscale(x), p=0.2)
        if "blur" in self.names:
            x = apply_to_some(x, gaussian_blur(x), p=0.5)
        return (x - self.mean.to(x.device)) / self.std.to(x.device)


def apply_to_some(x, changed, p):
    # Each image takes the changed version with probability p, and stays as it is otherwise.
    use = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p
    return torch.where(use, changed, x)


def uniform(x, low, high):
    # one random number per image, shaped [B, 1, 1, 1] so it multiplies an image batch
    return torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(low, high)


def random_resized_crop(x):
    """Cut a random box out of each image and resize it back to the full size.

    The box covers 8% to 100% of the area, with an aspect ratio of 3/4 to 4/3.
    grid_sample reads every image at its own box, so there is no loop.
    """
    b = x.shape[0]
    area = torch.empty(b, device=x.device).uniform_(0.08, 1.0)
    log_ratio = torch.empty(b, device=x.device).uniform_(math.log(3 / 4), math.log(4 / 3))
    ratio = torch.exp(log_ratio)
    # Width and height of the box as a share of the image. A box can't be wider than the image.
    w = torch.sqrt(area * ratio).clamp(max=1.0)
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    # Box center in grid coordinates, where the image goes from -1 to 1.
    cx = (torch.rand(b, device=x.device) * 2 - 1) * (1 - w)
    cy = (torch.rand(b, device=x.device) * 2 - 1) * (1 - h)

    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 2] = w, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)  # [B, 64, 64, 2]
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


GRAY_WEIGHTS = (0.299, 0.587, 0.114)  # how bright red, green and blue look to the eye
# RGB -> YIQ. Y is the brightness, I and Q hold the color. Turning (I, Q) changes the hue.
RGB_TO_YIQ = ((0.299, 0.587, 0.114), (0.5959, -0.2746, -0.3213), (0.2115, -0.5227, 0.3112))


def grayscale(x):
    weights = torch.tensor(GRAY_WEIGHTS, device=x.device).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)  # [B, 1, 64, 64]
    return gray.expand_as(x)  # still 3 channels, so the encoder input does not change


def color_jitter(x, brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2):
    """Random brightness, contrast, saturation and hue, different for each image.

    torchvision applies the four steps in a random order. Here the order is fixed.
    """
    x = (x * uniform(x, 1 - brightness, 1 + brightness)).clamp(0, 1)

    mean = grayscale(x).mean(dim=(1, 2, 3), keepdim=True)  # one gray level per image
    x = (mean + (x - mean) * uniform(x, 1 - contrast, 1 + contrast)).clamp(0, 1)

    gray = grayscale(x)
    x = (gray + (x - gray) * uniform(x, 1 - saturation, 1 + saturation)).clamp(0, 1)

    # Hue: turn the two color axes of YIQ by a random angle. hue=0.2 is up to 20% of a full turn.
    angle = uniform(x, -hue, hue).view(-1) * 2 * math.pi
    cos, sin = torch.cos(angle), torch.sin(angle)
    turn = torch.zeros(x.shape[0], 3, 3, device=x.device)
    turn[:, 0, 0] = 1
    turn[:, 1, 1], turn[:, 1, 2] = cos, -sin
    turn[:, 2, 1], turn[:, 2, 2] = sin, cos
    to_yiq = torch.tensor(RGB_TO_YIQ, device=x.device)
    matrix = torch.linalg.inv(to_yiq) @ turn @ to_yiq  # [B, 3, 3]: RGB -> YIQ -> turn -> RGB
    return torch.einsum("bij,bjhw->bihw", matrix, x).clamp(0, 1)


def gaussian_blur(x, kernel_size=7, sigma=(0.1, 2.0)):
    """Blur each image with its own random sigma.

    Blur kernels have to be odd, and 10% of 64 is 6, so the kernel is 7.
    A gaussian blur is a horizontal blur followed by a vertical one. groups=B*3
    gives every channel of every image its own kernel.
    """
    b, c, height, width = x.shape
    sigmas = torch.empty(b, 1, device=x.device).uniform_(*sigma)
    offsets = torch.arange(kernel_size, device=x.device) - kernel_size // 2  # -3 .. 3
    kernel = torch.exp(-offsets**2 / (2 * sigmas**2))  # [B, 7]
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    kernel = kernel.repeat_interleave(c, dim=0)  # [B*3, 7]

    pad = kernel_size // 2
    x = x.reshape(1, b * c, height, width)
    x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, kernel.view(b * c, 1, 1, kernel_size), groups=b * c)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, kernel.view(b * c, 1, kernel_size, 1), groups=b * c)
    return x.reshape(b, c, height, width)


def build_image_transforms(mean, std):
    # mean and std belong to the dataset: TINY_* or CIFAR_*
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.Normalize(mean, std),
        ]
    )
    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )
    return train_transform, eval_transform


def build_tiny_imagenet_transforms():
    return build_image_transforms(TINY_MEAN, TINY_STD)


# Corruptions for the robustness test. They get a batch of normalized images [B, 3, 64, 64].
def add_gaussian_noise(x, std):
    # the same kind of noise the denoising autoencoder sees in training
    return x + std * torch.randn_like(x)


def mask_square(x, size):
    # Hide one random size x size square in every image. No model saw this in training.
    # 0 is the mean color, because the images are normalized.
    x = x.clone()
    for image in x:
        top = torch.randint(0, 64 - size + 1, (1,)).item()
        left = torch.randint(0, 64 - size + 1, (1,)).item()
        image[:, top:top + size, left:left + size] = 0
    return x
