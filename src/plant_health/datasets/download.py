"""Download official archives and initial weights into the repository."""

from concurrent.futures import ThreadPoolExecutor
from torchvision.models import ResNet50_Weights, ConvNeXt_Tiny_Weights
import os
import shutil
import urllib.request
from plant_health.paths import DOWNLOADS, ROOT, WEIGHTS_DIR, relative

ASSETS = {
    str(
        DOWNLOADS / "plantnet_300K.zip"
    ): "https://zenodo.org/records/5645731/files/plantnet_300K.zip",
    str(
        DOWNLOADS / "plantwild.zip"
    ): "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip",
    str(
        WEIGHTS_DIR / "dinov2_vits14.pth"
    ): "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    str(WEIGHTS_DIR / "resnet50.pth"): ResNet50_Weights.IMAGENET1K_V1.url,
    str(WEIGHTS_DIR / "convnext_tiny.pth"): ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url,
}


def download(path, url):
    target = relative(path)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    temporary.replace(target)


def main():
    os.chdir(ROOT)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda item: download(*item), ASSETS.items()))


if __name__ == "__main__":
    main()
