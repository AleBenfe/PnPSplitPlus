import torch


class GaussianPSF:
    def __init__(self,
                 size: int,
                 sigma: str,
                 shape: int,
                 device: str='cpu'):
        """
        Class for generating a centered Gaussian Point Spread Function (PSF) 
        padded to match a target image shape.

        Attributes
        ----------
        __kernel : torch.Tensor
            The unpadded Gaussian PSF kernel of size `size x size`.
        __image : torch.Tensor
            The Gaussian PSF padded and centered within the target shape.
        __psfFFT : torch.Tensor
            The 2D Fourier transform of the padded PSF, useful for frequency-domain operations.
        device : str
            The device on which the tensors are allocated ('cpu' or 'cuda').

        Parameters
        ----------
        size : int
            Size of the Gaussian kernel (should ideally be odd for proper centering).
        sigma : float
            Standard deviation of the Gaussian function.
        shape : tuple of int
            Target shape (height, width) to which the PSF will be padded.
        device : str, optional
            Device to allocate the tensors on (default is 'cpu').

        Description
        -----------
        This class generates a 2D Gaussian PSF of specified `size` and `sigma`, 
        normalizes it (so it sums to 1), centers it within a tensor of shape `shape`, 
        and computes its 2D Fourier transform. The result can be used in image 
        simulation, convolution, or deconvolution workflows.
        """
        ax = torch.arange(size, device=device) - size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        psf = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        psf /= psf.sum()
        self.__kernel = psf

        psf_padded = torch.zeros(shape, device=device)
        center = [shape[0] // 2 - size // 2, shape[1] // 2 - size // 2]
        psf_padded[center[0]:center[0]+size, center[1]:center[1]+size] = psf
        self.__image = psf_padded
        self.__psfFFT = torch.fft.fft2(torch.fft.fftshift(psf_padded))
        self.device = device

    def fftshift(self):
        """
        Returns the PSF image after applying a 2D FFT shift.

        Returns
        -------
        torch.Tensor
            The padded PSF with zero-frequency component shifted to the center.
        """
        psf_shifted = torch.fft.fftshift(self.__image)
        return psf_shifted

    def kernel(self):
        """
        Returns the original unpadded Gaussian kernel.

        Returns
        -------
        torch.Tensor
            The PSF kernel of shape (size, size).
        """
        return self.__kernel
    
    def FFT(self):
        """
        Returns the Fourier transform of the padded PSF.

        Returns
        -------
        torch.Tensor
            The 2D FFT of the padded PSF.
        """
        return self.__psfFFT

    def conjFFT(self):
        """
        Returns the complex conjugate of the Fourier transform of the padded PSF.

        Returns
        -------
        torch.Tensor
            The complex conjugate of the PSF FFT.
        """
        return torch.conj(self.__psfFFT)

    
    def image(self):
        """
        Returns the padded PSF image (centered within the target shape).

        Returns
        -------
        torch.Tensor
            The PSF image of shape `shape`, padded and centered.
        """
        return self.__image
    
    def conv(self,
             x: torch.tensor,
             transpose: bool=False):
        """
        Applies convolution of input tensor `x` with the PSF (or its transpose).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (C, H, W), where C is the number of channels.
        transpose : bool, optional
            If True, applies transposed convolution (i.e., convolution with the complex conjugate 
            of the PSF in the frequency domain). Default is False.

        Returns
        -------
        torch.Tensor
            The convolved output tensor, same shape as input `x`.
        """
        if not torch.is_complex(x):
            img_fft = torch.fft.fft2(x)
        else:
            img_fft = x
            
        y = torch.zeros_like(x).to(self.device)

        for c in range(x.shape[0]):
            imgChan = img_fft[c]
            if transpose:
                blurred = torch.conj(self.__psfFFT) * imgChan
            else:
                blurred = self.__psfFFT * imgChan
            blurred = torch.fft.ifft2(blurred).real             
            y[c] = blurred

        return torch.clamp(y,0.0,1.0)
    
    def Tconv(self,x: torch.tensor):
        """
        Applies the transposed convolution (adjoint operation) using the PSF.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (C, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor after transposed convolution.
        """
        return self.conv(x,transpose=True)
    
    def Tikhonov(self,
                 b:torch.tensor,
                 gammaId: float=1):
        """
        Performs Tikhonov regularized deconvolution.

        Solves the inverse problem in the frequency domain:
            x = F^-1 [ F(b) / (|F(PSF)|^2 + gammaId) ]

        Parameters
        ----------
        b : torch.Tensor
            Observed (blurred) image tensor.
        gammaId : float, optional
            Regularization parameter to control the strength of Tikhonov regularization.
            Default is 1.

        Returns
        -------
        torch.Tensor
            The deblurred image tensor, values clamped between 0 and 1.
        """
        b.to(self.device)
        if not torch.is_complex(b):
            img_fft = torch.fft.fft2(b)
        else:
            img_fft = b

        Q = (torch.conj(self.__psfFFT)*self.__psfFFT) + gammaId
        return  torch.clamp(torch.fft.ifft2(img_fft / Q).real,0.0,1.0)

            