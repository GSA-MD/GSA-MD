# Developer guide

This guide explains how the image preprocessing and the formulas of the GSA-MD are implemented in the code.
The inputs, the outputs and the use of the code are described in the [README](../README.md) and in [MOREINFO.md](./MOREINFO.md).

- [Structure of the code](#structure-of-the-code)
- [Notation](#notation)
- [The image preprocessing](#the-image-preprocessing)
- [The modes](#the-modes)
- [The GSA-MD loop](#the-gsa-md-loop)
- [How the operations are made faster](#how-the-operations-are-made-faster)
- [Grid and accuracy](#grid-and-accuracy)
- [Tests](#tests)

## Structure of the code

| Directory in `gsa_md` | Content |
|---|---|
| `image_preprocessing` | filter, center and transfer the images to the reconstruction grid. Main function: `process_input_fluence_images` |
| `mode_basis` | definition of the modes, projection on the modes, sum of the modes, see [the modes](#the-modes) |
| `field_reconstruction` | GSA-MD loop, GSA loop, error and output. Main function: `field_reconstruction_GSA` |
| `plot_utilities` | plots of the results |

The functions that depend on the mode basis have a version for each basis, in `laguerre_gauss_modes.py` (cylindrical geometry)
and `hermite_gauss_modes.py` (cartesian geometry). The functions in `mode_basis_operations.py` call the right version depending on the geometry,
so the GSA-MD loop is the same for the two geometries.

### Main functions

The functions called by `main.py`, and the main functions that they call:

```mermaid
flowchart TD
    inputs["Inputs of the user:<br>dict_image_preprocessing, dict_mesh, dict_GSA"]

    subgraph preprocessing["process_input_fluence_images"]
        prepare["prepare_input_fluence_images<br>filter, first centers, energy at the reference plane"]
        transfer["transfer_fluence_images_to_reconstruction_grid<br>effective radius, transfer to the grid, masks"]
        prepare --> transfer
    end

    subgraph reconstruction["field_reconstruction_GSA"]
        amplitude["compute_experimental_field_amplitudes"]
        phase["gaussian_phase"]
        choice{"use_Mode_Decomposition"}
        gsamd["GSA_MD"]
        gsa["GSA"]
        output["final_output_dump"]
        amplitude --> phase --> choice
        choice -- True --> gsamd --> output
        choice -- False --> gsa --> output
    end

    plots["Plots:<br>plot_error_evolution, plot_diffraction,<br>plot_lineouts, plots_reconstructed_fluence"]

    inputs --> prepare
    transfer --> amplitude
    output --> plots
```

The operations of `GSA_MD` are shown in [the GSA-MD loop](#the-gsa-md-loop).

### Content of the dictionaries

The data are stored in three dictionaries, given as inputs to the functions, which add their results to them:
- `dict_image_preprocessing`: images, measured points, energy at the reference plane;
- `dict_mesh`: coordinates of the planes and of the grid;
- `dict_GSA`: parameters and results of the reconstruction. It contains `dict_mode_basis`, with the parameters of the modes, their fields and their coefficients.

The next tables show which part of the code writes each quantity and which parts use it. The inputs are described in [MOREINFO.md](./MOREINFO.md). In the tables:
- preprocessing: functions called by `process_input_fluence_images`;
- modes: functions in the directory `mode_basis`;
- loop: `GSA_MD` or `GSA`, and the functions that prepare them;
- output: computation of the error, final fluence and lineouts;
- plots: functions in the directory `plot_utilities`.

**`dict_image_preprocessing`**

| Content | Written by → used by |
|---|---|
| `geometry` | user → all |
| `input_fluence_images`, `length_per_pixel` | user → preprocessing |
| `threshold`, `median_filter_size`, `r_max_coordinate_change` | user or default → preprocessing |
| `allow_partially_measured_planes` | user or default → preprocessing, output |
| `index_reference_plane` | user or default → preprocessing, loop (`GSA`), output (`GSA`) |
| `y0_at_planes`, `z0_at_planes` | user or preprocessing → preprocessing |
| `filtered_images_no_background_noise`, `spline_coefficients_of_images` | preprocessing → preprocessing |
| `r_max_effective` | preprocessing → preprocessing |
| `measured_region_circular`, `measured_region_cartesian` | preprocessing → preprocessing |
| `energy_reference_plane` | preprocessing → preprocessing, modes, loop (`GSA_MD`) |
| `inside_r_max`, `inside_r_max_and_measured` | preprocessing → loop, output |
| `fluence_exp_images_circular` (cylindrical geometry) | preprocessing → loop, output, plots |
| `fluence_exp_images_cartesian` | preprocessing → loop (cartesian geometry), output, plots |

**`dict_mesh`**

| Content | Written by → used by |
|---|---|
| `plane_x_coordinates` | user → all |
| `nr_converted_image`, `ntheta` or `ny_converted_image`, `nz_converted_image` | user or default → preprocessing |
| `r_mesh`, `theta_mesh` (cylindrical geometry) | preprocessing → modes, loop, output, plots |
| `y_mesh`, `z_mesh` | preprocessing → modes and loop (cartesian geometry), plots |

**`dict_GSA`**

| Content | Written by → used by |
|---|---|
| `lambda_0` | user → modes, loop |
| `N_iterations`, `iterations_between_outputs` | user → loop, plots |
| `use_Mode_Decomposition` | user → loop, output |
| `use_initial_Gaussian_phase` | user or default → loop |
| `propagator` (only `GSA`) | user or default → loop, output |
| `waist_gaussian_beam_phase` (only `GSA`) | user → loop |
| `dict_mode_basis` (only `GSA_MD`) | user, modes, loop → modes, loop, output |
| `field_amplitude_exp` | loop → loop, output (`GSA`) |
| `initial_gaussian_beam_phase` | loop → loop |
| `phase_ref_plane`, `amplitude_ref_plane` (only `GSA`) | loop → output |
| `spatial_frequencies_y`, `spatial_frequencies_z`, `propagating_frequencies`, `propagator_phase_ov_distance` (only `GSA`) | loop → loop, output |
| `error_fit`, `time_output` | output → plots |
| `fluence_reconstruction_circular` or `fluence_reconstruction_cartesian` | output → plots |
| lineouts, with a name ending with `_axis_y` or `_axis_z` | output → plots |

**`dict_mode_basis`, inside `dict_GSA`**

| Content | Written by → used by |
|---|---|
| `waist_0`, `x_focus` | user → modes, loop (initial phase) |
| `Max_LG_index_p`, `Max_LG_index_l` or `Max_HG_index_m`, `Max_HG_index_n` | user → modes |
| `LG_mode_type`, `use_numba` | user or default → modes |
| `LG_fields_at_x_r`, `LG_fields_at_theta` or `HG_m_fields_at_x`, `HG_n_fields_at_x` | modes → modes |
| `Coeffs_LG_pl` or `Coeffs_HG_mn` | loop → output |

To compute the field at other planes, only the parameters of the modes and the coefficients are necessary, with a new `dict_mesh`:
the fields of the modes are computed again on the new mesh.

## Notation

| Symbol | Meaning |
|---|---|
| $`x`$ | propagation coordinate (`plane_x_coordinates`) |
| $`r,\theta`$ or $`y,z`$ | transverse coordinates in cylindrical geometry (`r_mesh`, `theta_mesh`) or cartesian geometry (`y_mesh`, `z_mesh`) |
| $`dS`$ | area of a grid point, $`r\,dr\,d\theta`$ or $`dy\,dz`$ |
| $`F_\mathrm{exp}`$ | measured fluence at a plane (square of `field_amplitude_exp`) |
| $`E`$ | transverse part of the complex envelope of the electric field at a plane, reconstructed by the code (`E_reconstructed`) |
| $`M_j`$ | field of the mode $`j`$ at a plane, where $`j`$ represents the two indices of the mode, see [the modes](#the-modes) |
| $`C_j`$ | coefficient of the mode $`j`$, which does not depend on $`x`$ (`Coeffs_MD`) |
| $`W`$ | energy at the reference plane (`energy_reference_plane`) |

**Definition of $`E`$.** The laser is assumed to have a paraxial propagation along $`x`$ and negligible spatio-temporal couplings.
Therefore, the complex envelope of its electric field is the product of a transverse part $`E`$ and a time envelope $`T`$, which is the same at all the points of the transverse plane.
The electric field of the laser (for a linear polarization) is

```math
\begin{aligned}
E_\mathrm{laser}(x,y,z,t) = \mathrm{Re}\big[ & E(x,y,z)\;T\left(t-x/c\right) \\
& \times e^{i(k_0x-\omega_0t)}\big]
\end{aligned}
```

where $`k_0=2\pi/\lambda_0`$, $`\omega_0=k_0c`$ and $`\lambda_0`$ is the carrier wavelength (`lambda_0`).
The code reconstructs only $`E`$, because the images do not contain information on $`T`$.
The units of $`E`$ are such that its fluence is equal to $`\lvert E\rvert^2`$. The conversion to V/m depends on the energy and on the time envelope of the laser.

The field $`E`$ as a sum of modes and the scalar product used to project a field $`A`$ on a mode $`M_j`$ are

```math
\begin{gathered}
E = \sum_j C_j M_j \\[6pt]
\langle A,M_j\rangle = \int A\, M_j^*\, dS
\end{gathered}
```

The modes are orthonormal, i.e. $`\langle M_i,M_j\rangle`$ is equal to 1 if $`i=j`$ and to 0 otherwise. Therefore

```math
\begin{gathered}
\langle E,M_j\rangle = C_j \\[6pt]
\int |E|^2\, dS = \sum_j |C_j|^2
\end{gathered}
```

These two properties are used in the GSA-MD loop. The integrals are computed with the rectangle rule.

## The image preprocessing

Implemented in `image_preprocessing/preprocessing_functions.py`. The function `process_input_fluence_images` prepares the measured fluence $`F_\mathrm{exp}`$
used by the reconstruction. It calls two functions, then it saves the dictionaries in the directory `outputs`.
The arrays that can be computed again, or that are not used by the reconstruction, are not saved to reduce the size of the file.

**Operations that do not depend on the centers of the images.** The function `prepare_input_fluence_images` calls:

1. `check_preprocessing_and_mesh_inputs`: check the inputs and set the default values of the missing ones.

2. `filter_and_remove_background_from_input_images`: apply the median filter to each image $`F_\mathrm{image}`$, if `median_filter_size` is larger than 1 (each image is filtered by a different thread).
Then subtract the minimum of the image and set to zero the values below `threshold`:

```math
\begin{gathered}
F = F_\mathrm{image}-\min(F_\mathrm{image}) \\[6pt]
F = 0 \;\;\mathrm{where}\;\; F<\mathrm{threshold}
\end{gathered}
```

3. `find_image_centers`: if the centers $`y_0,z_0`$ of the images are not given by the user, use the position of the maximum of each image.

4. `compute_reference_plane_energy`: compute the energy at the reference plane from the filtered image, where $`\Delta`$ is the size of a pixel (`length_per_pixel`):

```math
W = \sum F_\mathrm{reference}\,\Delta^2
```

5. `compute_spline_coefficients_of_images`: compute the coefficients used to interpolate the images (see below).

**Operations that depend on the centers of the images.** The function `transfer_fluence_images_to_reconstruction_grid` calls:

6. `compute_effective_r_max`: compute $`r_\mathrm{max}`$ (`r_max_effective`), the radius beyond which the fluence is set to zero.
It is equal to `r_max_coordinate_change`, or if this is not given to the radius of the largest disc, around the centers, contained in all the images.

7. `transfer_fluence_images_to_cylindrical_grid` or `transfer_fluence_images_to_cartesian_grid`: transfer the images to the reconstruction grid (see below).

8. `create_mask_inside_r_max`: create the masks of the measured points (see below).

To try different centers, e.g. in an optimization, `prepare_input_fluence_images` can be called only once, and `transfer_fluence_images_to_reconstruction_grid` for each set of centers.

**Reconstruction grid.** Its spacing along $`r`$, or $`y`$ and $`z`$, is equal to the size of a pixel, and its origin is the center of the images.
In cylindrical geometry, with $`i`$ and $`j`$ starting from 0:

```math
\begin{gathered}
r_i = \left(i+\tfrac{1}{2}\right)\Delta \\[6pt]
\theta_j = \frac{2\pi j}{n_\theta}
\end{gathered}
```

The point $`r=0`$ is not included. The number of points along $`\theta`$ must be a multiple of 4, so that the grid contains the half axes $`y>0`$, $`z>0`$, $`y<0`$ and $`z<0`$, used for the lineouts.
In cartesian geometry, the grid is symmetric around the origin. The number of points along each axis must be even if the number of pixels of the image along that axis is even, and odd if it is odd.

**Transfer of the images.** The fluence at each point of the grid is interpolated from the pixels of the image, using `map_coordinates` of `scipy` with splines of order 2 (cylindrical geometry in the first line, cartesian in the second):

```math
\begin{gathered}
F(r,\theta) = F_\mathrm{image}\left(y_0+r\cos\theta,\,z_0+r\sin\theta\right) \\[6pt]
F(y,z) = F_\mathrm{image}\left(y_0+y,\,z_0+z\right)
\end{gathered}
```

With splines, an image is a sum of functions $`B`$, one for each pixel, which are different from zero only near that pixel:

```math
F_\mathrm{image}(y,z) = \sum_{ij} c_{ij}\,B\left(\frac{y}{\Delta}-i\right)B\left(\frac{z}{\Delta}-j\right)
```

The coefficients $`c_{ij}`$ depend on all the pixels of the image, but not on the points where it is interpolated, and computing them is slower than using them.
For this reason they are computed only once, and not each time that the centers change. In cylindrical geometry, the image is interpolated only at the radii inside $`r_\mathrm{max}`$.

The fluence is set to zero for $`r>r_\mathrm{max}`$ and outside the image. Then each image is multiplied by a constant, to have the same energy at all the planes:

```math
F_\mathrm{exp} = F\,\frac{W}{\int F\,dS}
```

This is necessary because the energy of a sum of modes does not change during the propagation.
At the end, the small negative values that can be created by the interpolation are set to zero, because the reconstruction uses $`\sqrt{F_\mathrm{exp}}`$.

In cylindrical geometry, the images are also transferred to a cartesian grid with the size of the input images. This is used only in the plots and lineouts, to check the interpolation,
thus it can be avoided with the argument `compute_cartesian_images_for_check = False` of `transfer_fluence_images_to_reconstruction_grid`.

**Masks.** A fluence equal to zero can be a measured value or a point that was not measured. The difference is stored in arrays of booleans:

| Array in `dict_image_preprocessing`                       | `True` where                                                   |
|-----------------------------------------------------------|----------------------------------------------------------------|
| `inside_r_max`                                            | $`r<r_\mathrm{max}`$                                           |
| `measured_region_circular`, `measured_region_cartesian`   | the point is inside the image of the plane                     |
| `inside_r_max_and_measured`                               | both conditions are satisfied                                  |

In this guide, the measured points are those where `inside_r_max_and_measured` is `True`: only in these points the reconstruction corrects the field and computes the error.
If `allow_partially_measured_planes = False`, the disc of radius $`r_\mathrm{max}`$ must be inside all the images, thus the measured points are the same at all the planes.

## The modes

With $`x_R=\pi w_0^2/\lambda_0`$ the Rayleigh length of a Gaussian beam with waist $`w_0`$ (`waist_0`), $`k_0=2\pi/\lambda_0`$,
and $`x`$ measured from the focal plane of the modes (`x_focus`), all the modes use

```math
\begin{gathered}
w(x) = w_0\sqrt{1+x^2/x_R^2} \\[6pt]
R(x) = x\,(1+x_R^2/x^2) \\[6pt]
\phi(x) = \arctan(x/x_R)
\end{gathered}
```

Each mode is the product of two functions of one transverse coordinate each. Only these functions are stored.

**Laguerre-Gauss modes (cylindrical geometry)**

```math
LG^{pl}(x,r,\theta) = LG^{p|l|}(x,r)\, e^{il\theta}
```

```math
\begin{aligned}
LG^{p|l|}(x,r) = & \;\frac{1}{w}\sqrt{\frac{2\,p!}{\pi\,(p+|l|)!}} \left(\frac{\sqrt{2}\,r}{w}\right)^{|l|} \\
& \times L_p^{|l|}\left(\frac{2r^2}{w^2}\right) e^{-r^2/w^2} \\
& \times e^{ik_0r^2/2R}\, e^{-i(2p+|l|+1)\phi}
\end{aligned}
```

where $`L_p^{\lvert l\rvert }`$ are the generalized Laguerre polynomials. This is the definition of the `helical` modes.
The `sinusoidal` modes use $`\cos(l\theta)`$ and $`\sin(l\theta)`$ instead of $`e^{il\theta}`$, with a factor $`\sqrt{2}`$ for $`l>0`$.

Arrays in `dict_mode_basis`:
- `LG_fields_at_x_r`: $`LG^{p\lvert l\rvert }(x,r)`$, $`l\ge0`$, with shape `(Max_LG_index_p+1,Max_LG_index_l+1,number_of_planes,nr)`;
- `LG_fields_at_theta`: $`e^{il\theta}`$, $`l\ge0`$, with shape `(Max_LG_index_l+1,ntheta)`;
- `Coeffs_LG_pl`: $`C_{pl}`$, all the $`l`$, with shape `(Max_LG_index_p+1,2*Max_LG_index_l+1)`.

The order of the azimuthal modes in `Coeffs_LG_pl` is $`l=0,1,\dots,L,-1,\dots,-L`$, with $`L`$ = `Max_LG_index_l`
(or first the modes with $`\cos(l\theta)`$, then those with $`\sin(l\theta)`$). `LG_azimuthal_part_all_modes` returns the functions of $`\theta`$ in this order.

**Hermite-Gauss modes (cartesian geometry)**

```math
HG^{mn}(x,y,z) = HG^m(x,y)\, HG^n(x,z)
```

```math
\begin{aligned}
HG^m(x,y) = & \;\left(\frac{2}{\pi}\right)^{1/4}\frac{1}{\sqrt{2^m\, m!\, w}} \\
& \times H_m\left(\frac{\sqrt{2}\,y}{w}\right) e^{-y^2/w^2} \\
& \times e^{ik_0y^2/2R}\, e^{-i(m+1/2)\phi}
\end{aligned}
```

where $`H_m`$ are the Hermite polynomials.

Arrays in `dict_mode_basis`:
- `HG_m_fields_at_x`: $`HG^m(x,y)`$, with shape `(Max_HG_index_m+1,number_of_planes,ny)`;
- `HG_n_fields_at_x`: $`HG^n(x,z)`$, with shape `(Max_HG_index_n+1,number_of_planes,nz)`;
- `Coeffs_HG_mn`: $`C_{mn}`$, with shape `(Max_HG_index_m+1,Max_HG_index_n+1)`.

## The GSA-MD loop

Implemented in `field_reconstruction/GSA_MD_loop.py`.

```mermaid
flowchart TD
    modes["check_mode_basis_inputs<br>store_mode_basis_fields"]
    start["project_field_on_mode_basis<br>first estimate of the coefficients, from the first plane"]

    subgraph loop["For each iteration and for each plane"]
        field["Step 1: reconstruct_field_at_plane<br>field E at this plane from the coefficients"]
        delta["Step 2: compute_delta<br>comparison with the measured fluence"]
        projection["Step 3: project_field_on_mode_basis<br>projection of the corrected field"]
        normalization["Step 4: normalize_coefficients<br>energy equal to that of the reference plane"]
        average["Step 5: average with the previous coefficients,<br>normalize_coefficients, save_Coeffs_MD"]
        field --> delta --> projection --> normalization --> average
        average -- next plane --> field
    end

    error["compute_error_and_dump_output<br>every iterations_between_outputs iterations"]

    modes --> start --> field
    average -- after the last plane --> error
    error -- next iteration --> field
```

**Start.** At the first plane, the coefficients are the projection of the measured amplitude, with an optional Gaussian beam phase $`\varphi_0`$,
then they are normalized (step 4):

```math
C_j = \langle \sqrt{F_\mathrm{exp}}\, e^{i\varphi_0},M_j\rangle
```

**Loop.** At each iteration, these steps are repeated for each plane:

1. Compute the field at the plane with the present coefficients (`reconstruct_field_at_plane`):

```math
E = \sum_j C_j M_j
```

2. Compare its fluence with the measured one (`compute_delta`). $`\delta`$ is set to zero where there are no measured points:

```math
\delta = \frac{F_\mathrm{exp}-|E|^2}{\max(F_\mathrm{exp})}
```

3. Correct the amplitude of the field, without changing its phase, and project it on the modes.
The amplitude increases where the reconstructed fluence is too low and decreases where it is too high:

```math
\begin{gathered}
E_\mathrm{corrected} = E\, e^{\delta} \\[6pt]
C_j^\mathrm{plane} = \langle E_\mathrm{corrected},M_j\rangle
\end{gathered}
```

4. Normalize the coefficients, to have a total energy equal to $`W`$ (`normalize_coefficients`):

```math
C_j^\mathrm{plane} \rightarrow C_j^\mathrm{plane}\sqrt{W/\textstyle\sum_i|C_i^\mathrm{plane}|^2}
```

5. Take the average with the previous coefficients, and normalize the result as in step 4:

```math
C_j \rightarrow \frac{1}{2}\left(C_j+C_j^\mathrm{plane}\right)
```

**Error.** The error at each plane (`compute_error_and_dump_output`) is computed with the measured points:

```math
\mathrm{error} = \sqrt{\frac{\sum\left(|E|^2-F_\mathrm{exp}\right)^2}{\sum F_\mathrm{exp}^2}}
```

All the grid points have the same weight in the sums, also in cylindrical geometry.

## How the operations are made faster

### Two sums over one index instead of a sum over two indices

Since each mode is the product of two functions of one coordinate, the sum over the modes can be computed in two steps, e.g. for the LG modes:

```math
\begin{gathered}
S_l(r) = \sum_p C_{pl}\, LG^{p|l|}(r) \\[6pt]
E(r,\theta) = \sum_l S_l(r)\, e^{il\theta}
\end{gathered}
```

The projection is computed in the same way, first integrating over $`\theta`$, then over $`r`$:

```math
\begin{gathered}
A_l(r) = \int A(r,\theta)\, e^{-il\theta}\, d\theta \\[6pt]
\langle A,LG^{pl}\rangle = \int A_l(r)\, \left[LG^{p|l|}(r)\right]^* r\, dr
\end{gathered}
```

With $`N_p`$ and $`N_l`$ modes along the two indices, and $`n_r`$ and $`n_\theta`$ grid points, the number of operations is proportional to
$`N_pN_ln_r+N_ln_rn_\theta`$ instead of $`N_pN_ln_rn_\theta`$. The same is done for the HG modes.

These steps are matrix products, computed by `numpy` in `reconstruct_LG_E`, `compute_LG_coefficients`, `reconstruct_HG_E`, `compute_HG_coefficients`.
If `use_numba = True`, the functions in `mode_basis_numba.py` compute the same sums with loops.
The two options give the same results, except for the rounding errors: a change in one version must be done also in the other.

### No copies of the LG modes

$`LG^{p\lvert l\rvert }`$ is the same for $`l`$ and $`-l`$, and its array is large. For this reason:
- the operations with matrix products are done first for $`l\ge0`$, then for $`l<0`$ using a view of the same array, without copying it;
- in the projection, the conjugate of the modes is avoided by computing $`\int A_l\,[LG^{p\lvert l\rvert }]^*\,r\,dr = \left[\int A_l^*\,LG^{p\lvert l\rvert }\,r\,dr\right]^*`$, because $`A_l`$ is a much smaller array.

### Projection of the corrected field using only the measured region

The grid of the reconstruction is often larger than the region with measured points. The corrected field can be written as

```math
E_\mathrm{corrected} = E\,e^{\delta} = E + E\left(e^{\delta}-1\right)
```

The projection of the first term is already known, because the modes are orthonormal: $`\langle E,M_j\rangle = C_j`$. Therefore

```math
C_j^\mathrm{plane} = C_j + \left\langle E\left(e^{\delta}-1\right),M_j\right\rangle
```

The remaining term is equal to zero where $`\delta=0`$, i.e. where there are no measured points.
Thus $`E`$, $`\delta`$ and the integral are computed only in the smallest part of the grid containing the measured points of the plane, called `grid_region` in the code.
It is a couple of slices, one for each axis, found by `find_grid_region`.

The normalization of step 4 is done after adding the two terms, so in the loop `project_field_on_mode_basis` is called with `normalize=False`.

## Grid and accuracy

**Size of the grid.** The relation $`\langle E,M_j\rangle = C_j`$ is exact for an integral over the entire transverse plane.
If this integral is computed on a grid that does not contain all the energy of the modes, a part of it is missing.
In the loop this integral is not computed, thus the coefficients do not depend on the size of the grid, if the grid contains all the measured points.

This is true only if the modes are the same with all the grids. For this reason, their fields must be computed with the formulas above and not normalized on the grid.

The projection of the initial field does not use this relation, but the initial amplitude is zero where there are no measured points.

**Division by the norm of the modes.** If the grid does not contain all the energy of the modes, the projection of a field $`A`$ could be divided by the norm of the mode on the grid:

```math
C_j = \frac{\sum A\,M_j^*\,dS}{\sum |M_j|^2\,dS}
```

This is not sufficient, because on such a grid the modes are also not orthogonal to each other.
For example, $`\sum M_iM_j^*\,dS`$ is not zero for LG modes with the same $`l`$ and different $`p`$, thus the coefficients of these modes would be mixed.
In the loop this correction is not necessary, because the projection of $`E`$ is not computed.

**Energy check.** When the modes are stored, the code stops if less than 95% of the energy of a mode is inside the grid at one of the planes.
The energy of a mode outside the measured region is not constrained by the images.

**Grid spacing.** The grid must resolve the oscillations of the modes, whose number increases with their indices, and their phase $`k_0r^2/2R`$ far from the focal plane.
Along $`\theta`$, the fluence contains terms up to $`e^{\pm 2iL\theta}`$, with $`L`$ = `Max_LG_index_l`, thus with few azimuthal modes a small `ntheta` is sufficient.

## Tests

The tests are in the directory `tests`. The [README](../README.md) explains how to run them.

| File                      | What is checked                                                                                   |
|---------------------------|---------------------------------------------------------------------------------------------------|
| `test_preprocessing.py`   | preprocessing in the two geometries, images with an odd number of pixels, choice of the centers, saved files used again |
| `test_mode_basis.py`      | the projection of a sum of modes gives the initial coefficients, energy check, use of `numba`     |
| `test_propagators.py`     | propagation of a Gaussian beam with the two propagators of the GSA                                |
| `test_reconstruction.py`  | error of the example, plots, results independent of the grid size, same results with `numba`      |
| `test_tutorials.py`       | the tutorials run without errors                                                                  |

If a change of the algorithm modifies the results of the example, `reference_mean_error` in `test_reconstruction.py` must be updated.
