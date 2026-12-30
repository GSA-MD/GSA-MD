###### This file contains utilities used with both the HG and LG modes

import numpy as np

# The functions that use only a part of the grid receive a grid_region = (slice along the first axis, slice along the second axis),
# where the axes are r,theta for the LG modes and y,z for the HG modes. By default the whole grid is used.
whole_grid = (slice(None),slice(None))

def find_grid_region(mask):
    # Find the smallest grid_region containing all the points where the array mask, defined on the grid, is True
    indices_axis_0 = np.flatnonzero(np.any(mask,axis=1))
    indices_axis_1 = np.flatnonzero(np.any(mask,axis=0))
    return (slice(indices_axis_0[0],indices_axis_0[-1]+1),slice(indices_axis_1[0],indices_axis_1[-1]+1))

def normalize_coefficients(coefficients,energy_reference_plane):
    # The sum of the squared absolute values of the coefficients must be equal to the energy at the reference plane
    mode_energy_sum = np.sum(np.square(np.abs(coefficients)))
    return coefficients * np.sqrt(energy_reference_plane/mode_energy_sum)
