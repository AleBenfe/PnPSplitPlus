import numpy as np
import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.nn.init as init
from tqdm import tqdm
import skimage.metrics
from IPython.display import display, clear_output
from GaussPSF import GaussianPSF
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure

class PnPSplitPlus:
    """
    Plug-and-Play (PnP) Split algorithm for image reconstruction using a learned denoiser
    and a Gaussian PSF convolution model. This method incorporates a learned prior 
    via a denoiser into an optimization framework that includes auxiliary variables 
    and optional gamma scheduling.

    Parameters
    ----------
    psf : GaussianPSF
        Instance of a GaussianPSF class representing the blur kernel and associated FFT operations.
    g : torch.Tensor
        Observed blurry image (degraded input).
    denoiser : callable
        A denoising function or neural network (e.g., DnCNN) with signature `denoiser(x) -> x_denoised`.
    gammaI : float, optional
        Initial regularization parameter (default: 1000).
    b : float, optional
        Regularization parameter for balancing the auxiliary variable update (default: 1e-3).
    gammaSchedule : bool, optional
        If True, gamma is updated during iterations to improve convergence (default: True).
    maxit : int, optional
        Maximum number of iterations (default: 2500).
    alpha : float, optional
        Momentum-like parameter used in gamma scheduling (default: 1.001).
    mu : float, optional
        Growth rate for gamma when gamma scheduling is enabled (default: 1.001).
    init : list, optional
        Optional list [x, w1, w2, w3] for initializing internal variables. If empty, initializes from `g`.
    gammaMaxIter : int, optional
        Number of iterations for which gamma scheduling is applied. Default is `maxit // 2`.
    device : str, optional
        Torch device for computation ('cpu', 'cuda', or 'mps'). Default is 'mps'.

    Attributes
    ----------
    x : torch.Tensor
        Current estimate of the restored image.
    w1, w2, w3 : torch.Tensor
        Auxiliary variables for different sub-problems in the optimization.
    lw1, lw2, lw3 : torch.Tensor
        Dual variables (Lagrange multipliers) for each constraint.
    gammaVec : list of float
        List storing gamma values used during the iterations.
    gammaw : float
        Current value of the regularization parameter gamma.
    xOld, w1Old, w2Old, w3Old : torch.Tensor
        Copies of previous iteration variables used for gamma scheduling (if enabled).
    KL : torch.Tensor
        KL divergence value per iteration (if used for convergence tracking or visualization).
    PSNR_VEC : torch.Tensor
        PSNR values per iteration (if ground truth is known, for monitoring quality).
    kl_loss : torch.nn.KLDivLoss
        PyTorch KL divergence loss function (used internally, if applicable).
    """
    def __init__(self,
                 psf : GaussianPSF,
                 g: torch.Tensor,
                 denoiser, 
                 gammaI: float = 1000,
                 b: float = 1e-3,
                 gammaSchedule: bool = True,
                 maxit: int= 2500,
                 alpha: float = 1.001,
                 mu: float = 1.001,
                 init: list = [],
                 gammaMaxIter: int = [],
                 device: str="mps"):
        
        
        self.g = g
        self.PSF = psf
        self.gammaSchedule = gammaSchedule
        self.b = b
        self.denoiser = denoiser
        self.nIter = maxit
        self.alpha = alpha
        self.mu = mu
        self.device = device
        self.gammaMaxIter = maxit//2

        self.gammaVec = [gammaI]
        self.gammaw = self.gammaVec[0]

        if init==[]:
            # Initialization
            self.x = g.clone()
            self.w1 = psf.conv(self.x)
            self.w2 = self.x.clone()
            self.w3 = self.x.clone()
        else:
            self.x, self.w1, self.w2, self.w3 = init

        self.lw1 = 0.01*torch.ones_like(self.x)
        self.lw2 = 0.01*torch.ones_like(self.x)
        self.lw3 = 0.01*torch.ones_like(self.x)

        if self.gammaSchedule:
            self.xOld = self.x.clone()
            self.w1Old = self.w1.clone()
            self.w2Old = self.w2.clone()
            self.w3Old = self.w3.clone()

        self.kl_loss = nn.KLDivLoss(reduction="sum")
        self.KL = torch.zeros((self.nIter)).to(self.device)
        self.PSNR_VEC = torch.zeros((self.nIter)).to(self.device)

            

    def minimize(self):
        """
        Executes the main iterative loop of the PnP-Split optimization algorithm.

        At each iteration:
        - Updates `x` using Tikhonov-regularized inversion of the current estimates.
        - Updates `w1` via a closed-form solution involving the PSF convolution and `g`.
        - Updates `w2` using the provided learned denoiser.
        - Updates `w3` using non-negativity projection (clamping).
        - Updates the dual variables (`lw1`, `lw2`, `lw3`) via Lagrangian multipliers.
        - Updates the regularization parameter `gammaw` via the `gammaScheduler`, if enabled.
        - Computes and stores KL divergence loss for monitoring.

        Returns
        -------
        None
        """
        for i in tqdm(range(self.nIter)):

            self.x = self.PSF.Tikhonov(self.PSF.Tconv(self.w1-self.lw1) +(self.w2-self.lw2) + (self.w3-self.lw3),
                            gammaId=2)
            
            temp = self.PSF.conv(self.x) + self.lw1 - self.gammaw
            self.w1 = 0.5 * (temp + torch.sqrt(temp * temp +4*self.gammaw*self.g))
            del temp

            with torch.no_grad():
                self.w2 = self.denoiser.denoise(self.x+self.lw2)

            self.w3 = torch.clamp(self.x+self.lw3,min=0.0)
            
            self.gammaScheduler(i)
            
            self.lw1 = self.lw1 + self.PSF.conv(self.x)+self.b - self.w1
            self.lw2 = self.lw2 + self.x - self.w2
            self.lw3 = self.lw3 + self.x - self.w3

            self.KL[i] = self.kl_loss(torch.log(self.g),self.w1+self.b) + torch.sum(self.w1+self.b-self.g)


     
    def gammaScheduler(self,i):
        """
        Updates the gamma regularization parameter adaptively during optimization.

        This function balances the residual and update norms to either increase or 
        decrease `gammaw` based on convergence trends. Gamma is updated only if 
        `gammaSchedule` is enabled and the current iteration `i` is less than `gammaMaxIter`.

        Parameters
        ----------
        i : int
            Current iteration number.

        Returns
        -------
        None
        """
        if self.gammaSchedule and i<self.gammaMaxIter:
            r =  self.PSF.conv(self.x) +self.b - self.w1 + self.x - self.w2 + self.x - self.w3
            s = torch.sqrt(self.PSF.Tconv(self.xOld-self.x)**2 + (self.w1Old-self.w1)**2 + (self.w2Old-self.w2)**2+ (self.w3Old-self.w3)**2)
            if r.norm()>self.mu*s.norm()/self.gammaw:
                self.gammaw = self.alpha/self.gammaw
            if s.norm()/self.gammaw>self.mu*r.norm():
                self.gammaw = self.alpha*self.gammaw
            
            self.xOld = self.x.clone()
            self.w1Old = self.w1.clone()
            self.w2Old = self.w2.clone()
            self.w3Old = self.w3.clone()

        self.gammaVec.append(self.gammaw)
