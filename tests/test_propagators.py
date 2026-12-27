###### Tests of the propagators used by the GSA without mode decomposition,
###### comparing the propagation of a Gaussian beam with its analytical solution

import numpy as np
import pytest
from gsa_md.field_reconstruction import initialize_propagator,propagate_field

lambda_0         = 0.8e-6   # [m]
waist_0          = 17.6e-6  # [m]
length_per_pixel = 0.5e-6   # [m]

@pytest.mark.parametrize("propagator",["Fresnel","angular_spectrum"])
@pytest.mark.parametrize("ny,nz",[(400,400),(401,440)])
@pytest.mark.parametrize("distance",[1e-3,2e-3])
def test_propagation_of_gaussian_beam(propagator,ny,nz,distance):
    y_mesh             = (np.arange(ny)-(ny-1)/2)*length_per_pixel
    z_mesh             = (np.arange(nz)-(nz-1)/2)*length_per_pixel
    r_squared          = np.square(y_mesh[:,np.newaxis])+np.square(z_mesh[np.newaxis,:])
    dict_mesh          = {"y_mesh": y_mesh, "z_mesh": z_mesh}
    dict_GSA           = {"lambda_0": lambda_0, "propagator": propagator}
    dict_GSA           = initialize_propagator(dict_mesh,dict_GSA)

    E_focus            = np.exp(-r_squared/waist_0**2).astype(complex)
    E_propagated       = propagate_field(E_focus,distance,dict_mesh,dict_GSA)

    rayleigh_length    = np.pi*waist_0**2/lambda_0
    waist              = waist_0*np.sqrt(1.+(distance/rayleigh_length)**2)
    fluence_analytical = (waist_0/waist)**2*np.exp(-2*r_squared/waist**2)

    error_fluence      = np.linalg.norm(np.abs(E_propagated)**2-fluence_analytical)/np.linalg.norm(fluence_analytical)
    assert error_fluence < 1e-3

    # propagating back to the focal plane must return the initial field
    E_back_propagated  = propagate_field(E_propagated,-distance,dict_mesh,dict_GSA)
    assert np.linalg.norm(E_back_propagated-E_focus)/np.linalg.norm(E_focus) < 1e-3
