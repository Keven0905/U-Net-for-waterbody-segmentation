import torch

from nets.unet import Unet


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Unet().to(device).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 512, 512, device=device))
    print(model)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Output:", tuple(output.shape))
