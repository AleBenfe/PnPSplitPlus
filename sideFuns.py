import os
import torchvision.io
import torch
import pandas as pd
from torchvision.transforms.functional import to_pil_image

from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure
import skimage.metrics


def add_poisson_noise(image: torch.Tensor,
                      scaling_factor: float,
                      datatype: type=torch.float32) -> torch.Tensor:
    """
    Adds Poisson noise to a given image tensor.

    This simulates signal-dependent noise typically encountered in low-light or photon-limited
    imaging scenarios (e.g., microscopy, astronomy). The image is first scaled, noise is added
    using Poisson sampling, and the result is rescaled to [0, 1].

    Parameters
    ----------
    image : torch.Tensor
        Input image tensor with values typically in [0, 1] or [0, 255]. Can be of type float or int.
    scaling_factor : float
        Scaling factor used to simulate photon counts (higher values simulate brighter images with less noise).

    Returns
    -------
    torch.Tensor
        Noisy image tensor with values in [0, 1], of the same shape as the input.

    Notes
    -----
    - If the input image has integer type, it is converted to float.
    - If the image has values greater than 1, it is assumed to be in [0, 255] and is normalized to [0, 1].
    - The noise is sampled on the CPU using `torch.poisson`, which requires a non-negative float tensor.
    """
    if not image.is_floating_point():
        image = image.type(datatype)
    
    if image.max() > 1.0:
        image = image / 255.0

    scaled = image * scaling_factor
    noisy = torch.poisson(scaled.cpu())

    noisy = noisy / scaling_factor
    noisy = torch.clamp(noisy, 0.0, 1.0)

    return noisy


def loadImage(image_path: str,
              device: str='cpu'):
    """
    Loads an image from the given path and moves it to the specified device.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    device : str, optional
        Device to move the image tensor to ('cpu' or 'cuda'). Default is 'cpu'.

    Returns
    -------
    torch.Tensor
        A float tensor of shape (C, H, W) with values in [0, 1].

    Raises
    ------
    FileNotFoundError
        If the specified image path does not exist.

    Notes
    -----
    - The image is automatically scaled to the range [0, 1] if it contains values > 1.
    - The image is returned as a float tensor with 3 channels.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = torchvision.io.read_image(image_path).float()

    if image.max() > 1:
        image /= 255.0

    image = torch.clamp(image, 0.0, 1.0)

    image = image.to(device)

    return image

def saveData(nameDir: str,
             nameProblem: str,
             g: torch.tensor,
             rec: torch.tensor,
             gammaVec: list,
             loss: list):
    """
    Saves tensors and images related to an image restoration problem to disk.

    Parameters
    ----------
    nameDir : str
        Directory where the files will be saved. Created if it doesn't exist.
    nameProblem : str
        Prefix used to name the saved files.
    g : torch.Tensor
        Original input or ground truth image tensor.
    rec : torch.Tensor
        Reconstructed/restored image tensor.
    gammaVec : torch.Tensor
        Vector of gamma values used, typically for plotting or analysis.
    loss : torch.Tensor
        Loss values during optimization (e.g., per iteration).

    Files Saved
    -----------
    - {nameProblem}_g.pt        : Corrupted image tensor
    - {nameProblem}_rec.pt      : Reconstructed image tensor
    - {nameProblem}_gamma.pt    : Gamma values
    - {nameProblem}_loss.pt     : Loss values
    - {nameProblem}_G.png       : Corrupted image as PNG
    - {nameProblem}_REC.png     : Reconstructed image as PNG

    Notes
    -----
    - Image tensors are automatically converted to PIL and saved as PNG images.
    - All tensors are saved in PyTorch `.pt` format.
    """
    os.makedirs(nameDir, exist_ok=True)

    torch.save(g, f'{nameDir}/{nameProblem}_g.pt')
    torch.save(rec, f'{nameDir}/{nameProblem}_rec.pt')
    torch.save(gammaVec, f'{nameDir}/{nameProblem}_gamma.pt')
    torch.save(loss, f'{nameDir}/{nameProblem}_loss.pt')

    imgX = to_pil_image(rec)
    imgG = to_pil_image(g)

    imgX.save(f"{nameDir}/{nameProblem}_REC.png")
    imgG.save(f"{nameDir}/{nameProblem}_G.png")



class PerformanceMeasures:
    """
    Computes and stores performance metrics between ground truth and predicted images.

    Metrics included:
        - MSE (Mean Squared Error)
        - RE  (Relative Error)
        - PSNR (Peak Signal-to-Noise Ratio)
        - SSIM (Structural Similarity Index)

    Private attributes:
        __psnr (PeakSignalNoiseRatio): Object for computing PSNR.
        __ssim (StructuralSimilarityIndexMeasure): Object for computing SSIM.
        __DF (pandas.DataFrame): Table that stores the metric results for each image/file.

    Args:
        files (list of str): List of image/file names used as the DataFrame index.
        dr (float, optional): Data range used for PSNR and SSIM computation. Default is 1.0.
    """
    def __init__(self,
                 files: str,
                 dr: float = 1.0):
        self.__psnr = PeakSignalNoiseRatio(data_range=dr)  
        self.__ssim = StructuralSimilarityIndexMeasure(data_range=dr)
        self.__DF = pd.DataFrame(0.0,index=files,columns=['MSE','RE','PSNR','SSIM'])

    def evaluate(self,
                 name: str,
                 gt: torch.tensor,
                 target: torch.tensor):
        """
        Computes and stores the evaluation metrics between a ground truth image and a predicted image.

        Args:
            name (str): Identifier or name of the image (used as the row label in the DataFrame).
            gt (torch.Tensor): Ground truth image (PyTorch tensor).
            target (torch.Tensor): Predicted/reconstructed image to be compared (PyTorch tensor).

        Notes:
            - Input tensors must have the same shape and be properly normalized according to the data range.
            - Tensors are automatically moved to CPU and detached before processing.
        """
        MSE_Score   = skimage.metrics.mean_squared_error(gt.detach().cpu().numpy(),target.detach().cpu().numpy())
        PSNR_Score  = self.__psnr(gt.cpu().unsqueeze(0), target.cpu().unsqueeze(0))  
        SSIM_Score  = self.__ssim(gt.unsqueeze(0).cpu(), target.unsqueeze(0).cpu())
        RE_Score    = torch.norm(target.cpu()-gt.cpu())/torch.norm(gt.cpu())
        self.__DF.loc[name] = [MSE_Score,RE_Score,PSNR_Score,SSIM_Score]

    def print(self):
        """
        Prints the DataFrame containing evaluation metrics for all processed images.
        """
        print(self.__DF)

