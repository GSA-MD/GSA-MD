[![DOI](https://zenodo.org/badge/1064559720.svg)](https://doi.org/10.5281/zenodo.17306552)

# GSA-MD: a laser field reconstruction algorithm

### About
GSA-MD (Gerchberg-Saxton Algorithm with Mode Decomposition) is an open source 
code to reconstruct a laser pulse electromagnetic field (amplitude and phase) 
from fluence images measured at different transverse planes 
along the laser propagation axis. This operation, particularly relevant for 
high accuracy modeling of high intensity laser-plasma interaction, 
is necessary when no measurements are available for the laser wavefront.

The code does it by finding the coefficients of the decomposition of the field 
in paraxial modes (Hermite Gauss or Laguerre Gauss), allowing to easily propagate
the reconstructed laser field at an arbitrary point, e.g. for numerical simulations. 
Its description was first published in [Moulanier2023a]. 
In [Moulanier2023b] its use in high-accuracy Particle in Cell simulations is described.

An implementation of the Gerchberg-Saxton Algorithm without mode decomposition [GSA1972] 
is provided as well.

### Contributors
Ioaquin Moulanier implemented the GSA-MD in Python for his PhD thesis at the Laboratoire de Physique des Gaz et des Plasmas (LPGP), building on a first implementation in Fortran by Gilles Maynard. In that first Python implementation, described in [Moulanier2023a,Moulanier2023b], the algorithm speed was significantly improved through a `numba` parallelization, an improvement of the laser reconstruction technique and an efficient data storage strategy for the Hermite Gauss modes.

Francesco Massimo at LPGP worked on the implementation shared in this GitHub repository and 
on its formulation in cylindrical geometry with the Laguerre-Gauss modes.

The code benefitted also from contributions to the diagnostic and postprocessing scripts by Adrian Guerente, Mohamad Masckala, Oleksandra Khomyshyn and Theunis Lodewyk Steyn.

### Installation 
The GSA-MD implementation in this repository is written in Python.
The Python libraries required to install the code are listed in the file `requirements.txt`.

To install the code, first install Python 3. 
Then, `git clone` the code repository from GitHub.
Afterwards, open a Linux-like command line window, navigate to the downloaded code directory `gsa_md`
and run the installation command 

`python3 -m pip install -e .`

With the option `-e` (editable installation), Python uses directly the files in this directory.
Thus, the directory must not be moved or deleted after the installation, and the changes to the code
are taken into account without installing it again.
This option is necessary to run the example in `main.py`, which reads the files in the directory `examples`.

To install also the optional `numba` library (see the section on the computing time), use instead

`python3 -m pip install -e ".[numba]"`

If you prefer to use a virtual environment, activate it before the installation through `pip`.

If the installation was successful, you should be able to run 

`import gsa_md`

and use all the functions included in the library, e.g. for image preprocessing and plotting.

### How to run the code
In a directory, copy and paste, or create a symbolic link to the `main.py` file, which contains an example of complete workflow of laser reconstruction, including input image preprocessing, field reconstruction and result postprocessing.

The `main.py` file first executes a script, `examples/reconstruct_laser_HZDR_dataset/generate_input_files.py`, which creates and saves dictionaries that are then used by the field reconstruction and postprocessing functions of the `gsa_md` library. 

This example workflow reconstructs the field of a laser pulse from 5 fluence images contained in `examples/reconstruct_laser_HZDR_dataset/HZDR_dataset`. 

You can adapt these scripts (or merge them into one file) to use the `gsa_md` library functions to reconstruct the field of a laser pulse from your own dataset. 

The file `examples/reconstruct_laser_HZDR_dataset/generate_input_files.py` contains useful comments 
to guide the user in the definition of the reconstruction inputs.

### Tutorials
The directory `tutorials` contains tutorials in the form of Jupyter notebooks. They can be read directly on GitHub.
- `tutorial_1_first_reconstruction.ipynb`: step by step reconstruction of a laser field from the fluence images in `examples/reconstruct_laser_HZDR_dataset/HZDR_dataset`.

To run them, install the code in editable mode and Jupyter, then open the notebooks from the root directory of the repository:

`python3 -m pip install -e . notebook`

`python3 -m jupyter notebook tutorials`

### Documentation
The directory `doc` contains:
- [MOREINFO.md](./doc/MOREINFO.md): description of the method, of the inputs and of the outputs, for the users of the code;
- [DEVELOPER_GUIDE.md](./doc/DEVELOPER_GUIDE.md): structure of the code and formulas implemented, for those who want to modify it.

### Tests
The directory `tests` contains short tests of the mode operations, of the propagators and of a complete reconstruction,
and checks that the tutorials run without errors.
To run them, install the code in editable mode, `pytest` and the libraries to run the notebooks, then launch `pytest` from the root directory of the repository:

`python3 -m pip install -e . pytest nbclient ipykernel`

`python3 -m pytest tests`

If `numba` is not installed, the tests of the operations with `numba` are skipped. If `nbclient` or `ipykernel` is not installed, the test of the tutorials is skipped.
The same tests are automatically run by GitHub at every push and pull request.

### Computing time
The projections on the mode basis and the field reconstructions from the mode coefficients
are the most frequent operations of the GSA-MD. In this repository they are computed with matrix products, using the fact that
each mode is the product of two functions of one transverse coordinate each
(`y` and `z` for the Hermite-Gauss modes, `r` and `theta` for the Laguerre-Gauss modes).

Therefore, the reconstructions with this version of the code are faster than those reported
in [Massimo2026], where these operations were performed with loops over all the modes and grid points, parallelized with `numba`.
The algorithm is the same, but the projection of the reconstructed field is not computed again at each iteration, because its coefficients are already known.
In this way the results do not depend on the size of the grid used for the reconstruction,
therefore they can be slightly different from those in [Massimo2026] if part of the energy of the modes is outside the grid.
The implementation of these operations is explained in the [developer guide](./doc/DEVELOPER_GUIDE.md).

Setting `dict_mode_basis["use_numba"] = True`, loops parallelized with `numba` are used instead of the matrix products.
This can be slightly faster for Laguerre-Gauss modes and a small number of points along `theta`.

### How to cite the code

When publishing simulation results involving the GSA-MD, please cite the following article and repositories:

I. Moulanier et al, Fast laser field reconstruction method based on a Gerchberg–Saxton algorithm 
with mode decomposition, Journal of the Optical Society of America B, 40, 9, 2450 (2023),
https://doi.org/10.1364/JOSAB.489884

...

...

If help or changes in the code were obtained from GSA-MD developers, please acknowledge 
their participation in any subsequent publication or or presentation.

### References

[GSA1972] R. W. Gerchberg, and W. O. Saxton, A practical algorithm for the determination of the phase from image and diffraction plane pictures, Optik 35, 237 (1972).

[Moulanier2023a] I. Moulanier et al, Fast laser field reconstruction method based on a Gerchberg–Saxton algorithm with mode decomposition, Journal of the Optical Society of America B, 40, 9, 2450 (2023), https://doi.org/10.1364/JOSAB.489884

[Moulanier2023b] I. Moulanier et al., Modeling of the driver transverse profile for laser wakefield electron acceleration at APOLLON research facility, Physics of Plasmas 30, 053109 (2023) https://doi.org/10.1063/5.0142894

[Massimo2026] F. Massimo et al., Phys. Rev. E 2026 https://link.aps.org/doi/10.1103/m1lt-wz5h
