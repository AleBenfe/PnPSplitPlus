## Plug & Play Splitting Techniques for Poisson Image Restoration

Implementation of the PnPSplit+ algorithm described in [_Plug & Play Splitting Techniques for Poisson Image Restoration_](https://www.arxiv.org/abs/2507.19378).

### Prerequisite
The code employs Python 3.13.0, torch 2.6.0

`pip install -r requirements.txt`

Two different denoisers are already included:
 - a firmly non expansive one, available from [PnP-MMO-imaging](https://github.com/basp-group/PnP-MMO-imaging) 
 - a classical convolutional neural network, based on [_Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising_](https://ieeexplore.ieee.org/document/7839189)

 To select in which regime (convergent or not) perform the computation, set the variable `convergenceGuarantees` to `True` or `False`. One can employ a different denoiser in both cases, provided that it contains the method `denoise` for being invoked inside PnPSplit+ algorithm.

### Acknowledgments
This repository contains part of the code from [PnP-MMO-imaging](https://github.com/basp-group/PnP-MMO-imaging) and it has been updated to be used also with Apple Metal technology. 
### Citation
>
>      @misc{benfenati2025plugplaysplittingtechniques,
>      title={Plug and Play Splitting Techniques for Poisson Image Restoration}, 
>      author={Alessandro Benfenati},
>      year={2025},
>      eprint={2507.19378},
>      archivePrefix={arXiv},
>      primaryClass={math.NA},
>      url={https://arxiv.org/abs/2507.19378}, 
>      }
