###### Tests of the projection on the mode basis and of the field reconstruction from the mode coefficients.
###### A field is built from known coefficients, then the projection must return the same coefficients.

import numpy as np
import pytest
import matplotlib.pyplot as plt
from gsa_md.mode_basis import *

lambda_0                 = 0.8e-6                    # [m]
waist_0                  = 20e-6                     # [m]
plane_x_coordinates      = np.array([0.,1e-3])       # [m]
i_plane                  = 1                         # plane out of focus, where the modes have a curved phase
dict_image_preprocessing = {"energy_reference_plane": 1.}

# different grids along y and z, to distinguish the operations along the two axes
dict_mesh_cartesian      = {
                            "plane_x_coordinates" : plane_x_coordinates,
                            "y_mesh"              : np.linspace(-150e-6,150e-6,200),
                            "z_mesh"              : np.linspace(-170e-6,170e-6,240)
                           }

dict_mesh_cylindrical    = {
                            "plane_x_coordinates" : plane_x_coordinates,
                            "r_mesh"              : (np.arange(200)+0.5)*0.75e-6,
                            "theta_mesh"          : 2*np.pi/36*np.arange(36)
                           }

def random_coefficients(shape):
    # random complex coefficients, with total energy equal to 1
    random_generator = np.random.default_rng(0)
    coefficients     = random_generator.normal(size=shape)+1j*random_generator.normal(size=shape)
    return coefficients/np.linalg.norm(coefficients)

def create_HG_mode_basis(Max_HG_index_m,Max_HG_index_n):
    dict_mode_basis  = {
                        "waist_0"        : waist_0,
                        "x_focus"        : 0.,
                        "Max_HG_index_m" : Max_HG_index_m,
                        "Max_HG_index_n" : Max_HG_index_n
                       }
    return store_HG_mode_basis_fields(lambda_0,dict_mesh_cartesian,dict_mode_basis)

def create_LG_mode_basis(LG_mode_type):
    dict_mode_basis  = {
                        "waist_0"        : waist_0,
                        "x_focus"        : 0.,
                        "Max_LG_index_p" : 4,
                        "Max_LG_index_l" : 2,
                        "LG_mode_type"   : LG_mode_type
                       }
    return store_LG_mode_basis_fields(lambda_0,dict_mesh_cylindrical,dict_mode_basis)

@pytest.mark.parametrize("Max_HG_index_m,Max_HG_index_n",[(4,4),(3,5),(5,3)])
def test_HG_projection_returns_initial_coefficients(Max_HG_index_m,Max_HG_index_n):
    dict_mode_basis        = create_HG_mode_basis(Max_HG_index_m,Max_HG_index_n)
    coefficients           = random_coefficients((Max_HG_index_m+1,Max_HG_index_n+1))
    field                  = HG_reconstruct_field_at_plane(coefficients,i_plane,dict_mode_basis)
    projected_coefficients = project_field_on_HG_modes(field,i_plane,dict_image_preprocessing,dict_mesh_cartesian,dict_mode_basis)
    assert np.linalg.norm(projected_coefficients-coefficients) < 1e-10

@pytest.mark.parametrize("LG_mode_type",["helical","sinusoidal"])
def test_LG_projection_returns_initial_coefficients(LG_mode_type):
    dict_mode_basis        = create_LG_mode_basis(LG_mode_type)
    coefficients           = random_coefficients((5,5))
    field                  = LG_reconstruct_field_at_plane(coefficients,i_plane,dict_mode_basis)
    projected_coefficients = project_field_on_LG_modes(field,i_plane,dict_image_preprocessing,dict_mesh_cylindrical,dict_mode_basis)
    # the tolerance is larger than for the HG modes due to the numerical integration along r
    assert np.linalg.norm(projected_coefficients-coefficients) < 1e-3

# The mesh must contain at least 95% of the energy of each mode at all the planes, otherwise the execution must stop.
# The plane out of focus is important with the smallest waist, which has the largest diffraction.
waists_and_mesh_sizes = [
                         # waist [m], maximum radius or half size of the mesh [m], the modes are inside the mesh
                         (10e-6,150e-6,True ),
                         (10e-6, 50e-6,False), # inside the mesh at the focus, but not at the plane out of focus
                         (20e-6,150e-6,True ),
                         (20e-6, 35e-6,False),
                         (40e-6,250e-6,True ),
                         (40e-6,100e-6,False),
                         (80e-6,400e-6,True ),
                         (80e-6,150e-6,False)
                        ]

@pytest.mark.parametrize("waist,mesh_size,modes_inside_mesh",waists_and_mesh_sizes)
@pytest.mark.parametrize("LG_mode_type",["helical","sinusoidal"])
def test_energy_check_of_LG_modes(LG_mode_type,waist,mesh_size,modes_inside_mesh):
    dict_mesh       = {
                       "plane_x_coordinates" : plane_x_coordinates,
                       "r_mesh"              : (np.arange(400)+0.5)*mesh_size/400,
                       "theta_mesh"          : 2*np.pi/36*np.arange(36)
                      }
    dict_mode_basis = {"waist_0": waist,"x_focus": 0.,"Max_LG_index_p": 4,"Max_LG_index_l": 2,"LG_mode_type": LG_mode_type}
    if modes_inside_mesh:
        store_LG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)
    else:
        with pytest.raises(SystemExit):
            store_LG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)

@pytest.mark.parametrize("waist,mesh_size,modes_inside_mesh",waists_and_mesh_sizes)
def test_energy_check_of_HG_modes(waist,mesh_size,modes_inside_mesh):
    dict_mesh       = {
                       "plane_x_coordinates" : plane_x_coordinates,
                       "y_mesh"              : np.linspace(-mesh_size,mesh_size,400),
                       "z_mesh"              : np.linspace(-mesh_size,mesh_size,400)
                      }
    dict_mode_basis = {"waist_0": waist,"x_focus": 0.,"Max_HG_index_m": 8,"Max_HG_index_n": 8}
    if modes_inside_mesh:
        store_HG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)
    else:
        with pytest.raises(SystemExit):
            store_HG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)

def test_HG_operations_with_numba():
    pytest.importorskip("numba")
    dict_mode_basis        = create_HG_mode_basis(3,5)
    coefficients           = random_coefficients((4,6))
    results                = []
    for use_numba in [False,True]:
        dict_mode_basis["use_numba"] = use_numba
        field                  = HG_reconstruct_field_at_plane(coefficients,i_plane,dict_mode_basis)
        projected_coefficients = project_field_on_HG_modes(field,i_plane,dict_image_preprocessing,dict_mesh_cartesian,dict_mode_basis)
        results.append([field,projected_coefficients])
    np.testing.assert_allclose(results[1][0],results[0][0],rtol=0.,atol=1e-10*np.amax(np.abs(results[0][0])))
    np.testing.assert_allclose(results[1][1],results[0][1],rtol=0.,atol=1e-10)

@pytest.mark.parametrize("LG_mode_type",["helical","sinusoidal"])
def test_LG_operations_with_numba(LG_mode_type):
    pytest.importorskip("numba")
    dict_mode_basis        = create_LG_mode_basis(LG_mode_type)
    coefficients           = random_coefficients((5,5))
    results                = []
    for use_numba in [False,True]:
        dict_mode_basis["use_numba"] = use_numba
        field                  = LG_reconstruct_field_at_plane(coefficients,i_plane,dict_mode_basis)
        projected_coefficients = project_field_on_LG_modes(field,i_plane,dict_image_preprocessing,dict_mesh_cylindrical,dict_mode_basis)
        results.append([field,projected_coefficients])
    np.testing.assert_allclose(results[1][0],results[0][0],rtol=0.,atol=1e-10*np.amax(np.abs(results[0][0])))
    np.testing.assert_allclose(results[1][1],results[0][1],rtol=0.,atol=1e-10)

@pytest.mark.parametrize("l",[1,-1])
def test_plots_of_modes(l):
    # check that the plot functions run without errors, and that the modes with l and -l have the same amplitude along r
    dict_mesh       = {"plane_x_coordinates": plane_x_coordinates,"r_mesh": (np.arange(200)+0.5)*0.5e-6,"theta_mesh": 2*np.pi/36*np.arange(36)}
    dict_mode_basis = {"waist_0": waist_0,"x_focus": 0.,"Max_LG_index_p": 1,"Max_LG_index_l": 2,"LG_mode_type": "helical"}
    dict_mode_basis = store_LG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)
    plot_real_part_LG_mode(i_plane,1,l,dict_mesh,dict_mode_basis)
    plotted_field   = plt.gca().collections[0].get_array().reshape(200,36)
    # the two fields have the same value at theta = 0
    np.testing.assert_allclose(plotted_field[:,0],np.real(dict_mode_basis["LG_fields_at_x_r"][1,1,i_plane,:]))

    dict_mesh       = {"plane_x_coordinates": plane_x_coordinates,"y_mesh": (np.arange(200)-99.5)*1e-6,"z_mesh": (np.arange(210)-104.5)*1e-6}
    dict_mode_basis = {"waist_0": waist_0,"x_focus": 0.,"Max_HG_index_m": 1,"Max_HG_index_n": 2}
    dict_mode_basis = store_HG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis)
    plot_real_part_HG_mode(i_plane,1,2,dict_mesh,dict_mode_basis)
    plt.close("all")
