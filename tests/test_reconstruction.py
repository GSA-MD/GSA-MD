###### Test of a complete workflow (preprocessing, GSA-MD reconstruction, plots) with the example of the repository.
###### Fewer iterations and points along theta than in the example are used, to reduce the computing time.

import os
import numpy as np
import pytest
import matplotlib.pyplot as plt
from gsa_md.image_preprocessing  import *
from gsa_md.field_reconstruction import *
from gsa_md.mode_basis           import *
from gsa_md.plot_utilities       import *

root_dir                 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_script_path        = root_dir+"/examples/reconstruct_laser_HZDR_dataset/generate_input_files.py"

# mean reconstruction error over the planes, obtained with 40 iterations and ntheta = 72
reference_mean_error     = 0.04523

def test_reconstruction_and_plots_with_example(tmp_path,monkeypatch):
    # the input and output files are written in a temporary directory
    monkeypatch.chdir(tmp_path)
    with open(input_script_path) as file:
        exec(file.read(),{})

    dict_image_preprocessing           = np.load("inputs_by_the_user/inputs_image_preprocessing.npy", allow_pickle=True).item()
    dict_mesh                          = np.load("inputs_by_the_user/inputs_mesh.npy"               , allow_pickle=True).item()
    dict_GSA                           = np.load("inputs_by_the_user/inputs_GSA.npy"                , allow_pickle=True).item()

    dict_mesh["ntheta"]                    = 72
    dict_GSA ["N_iterations"]              = 40
    dict_GSA ["iterations_between_outputs"] = 10

    dict_image_preprocessing,dict_mesh = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    dict_GSA                           = field_reconstruction_GSA(dict_image_preprocessing,dict_mesh,dict_GSA)

    mean_error                         = np.mean(dict_GSA["error_fit"][-1])
    assert mean_error == pytest.approx(reference_mean_error,abs=1e-4)

    # check that the plot functions run without errors
    max_radius_for_plot                = 100e-6
    plot_error_evolution(dict_mesh,dict_GSA)
    plot_diffraction(dict_image_preprocessing,dict_mesh,dict_GSA)
    plot_lineouts(dict_image_preprocessing,dict_mesh,dict_GSA,max_radius_for_plot,orientation="horizontal")
    plots_reconstructed_fluence(dict_image_preprocessing,dict_mesh,dict_GSA,max_radius_for_plot,
                                relative_vmin=0,relative_vmax=0.7,polar_plot_shading="nearest")
    plt.close("all")

def reconstruct_synthetic_beam(geometry,half_size_of_the_grid,use_numba):
    # Reconstruct the fluence of a beam made of a few modes, measured only up to a radius r_max.
    # The grid spacing and the measured points are the same for all the values of half_size_of_the_grid
    lambda_0                 = 0.8e-6                         # [m]
    r_max                    = 60e-6                          # [m]
    grid_spacing             = 1e-6                           # [m]
    number_of_points         = int(round(half_size_of_the_grid/grid_spacing))
    dict_mesh                = {"plane_x_coordinates": np.array([-0.5e-3,0.,0.5e-3])}
    dict_mode_basis          = {"x_focus": 0., "use_numba": use_numba}
    if geometry=="cylindrical":
        dict_mesh["r_mesh"]     = (np.arange(number_of_points)+0.5)*grid_spacing
        dict_mesh["theta_mesh"] = 2*np.pi/24*np.arange(24)
        distance_from_center    = dict_mesh["r_mesh"][:,np.newaxis]*np.ones((1,24))
        area_of_points          = distance_from_center*grid_spacing*2*np.pi/24
        dict_mode_basis.update({"waist_0": 20e-6, "Max_LG_index_p": 4, "Max_LG_index_l": 2, "LG_mode_type": "helical"})
    else:
        dict_mesh["y_mesh"]     = (np.arange(2*number_of_points)-number_of_points+0.5)*grid_spacing
        dict_mesh["z_mesh"]     = dict_mesh["y_mesh"]
        distance_from_center    = np.hypot(dict_mesh["y_mesh"][:,np.newaxis],dict_mesh["z_mesh"][np.newaxis,:])
        area_of_points          = grid_spacing**2
        dict_mode_basis.update({"waist_0": 30e-6, "Max_HG_index_m": 4, "Max_HG_index_n": 4})

    # fluence of the beam at the planes
    random_generator         = np.random.default_rng(0)
    coefficients             = random_generator.normal(size=(5,5))+1j*random_generator.normal(size=(5,5))
    coefficients             = coefficients*np.exp(-np.add.outer(np.arange(5),np.arange(5)))
    dict_image_preprocessing = {"geometry": geometry}
    store_modes              = store_LG_mode_basis_fields if geometry=="cylindrical" else store_HG_mode_basis_fields
    dict_mode_basis          = store_modes(lambda_0,dict_mesh,dict_mode_basis)
    fluence                  = [np.square(np.abs(reconstruct_field_at_plane(coefficients,i_plane,dict_image_preprocessing,dict_mesh,dict_mode_basis)))
                                for i_plane in range(3)]
    inside_r_max             = distance_from_center < r_max
    fluence                  = np.array(fluence)*inside_r_max

    dict_image_preprocessing["inside_r_max"             ] = inside_r_max
    dict_image_preprocessing["inside_r_max_and_measured"] = np.array([inside_r_max]*3)
    dict_image_preprocessing["energy_reference_plane"   ] = np.sum(fluence[1]*area_of_points)
    dict_image_preprocessing["fluence_exp_images_circular" ] = fluence
    dict_image_preprocessing["fluence_exp_images_cartesian"] = fluence

    dict_GSA                 = {"lambda_0": lambda_0, "N_iterations": 20, "iterations_between_outputs": 20,
                                "use_Mode_Decomposition": True, "use_initial_Gaussian_phase": False, "dict_mode_basis": dict_mode_basis}
    os.makedirs("outputs",exist_ok=True)
    dict_GSA                 = field_reconstruction_GSA(dict_image_preprocessing,dict_mesh,dict_GSA)

    return dict_GSA["dict_mode_basis"]["Coeffs_LG_pl" if geometry=="cylindrical" else "Coeffs_HG_mn"]

@pytest.mark.parametrize("geometry",["cylindrical","cartesian"])
def test_reconstruction_does_not_depend_on_grid_size(geometry,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    # with the smallest grid, up to 5% of the energy of the highest order modes is outside the grid
    coefficients_small_grid  = reconstruct_synthetic_beam(geometry, 70e-6,use_numba=False)
    coefficients_large_grid  = reconstruct_synthetic_beam(geometry,150e-6,use_numba=False)
    assert np.linalg.norm(coefficients_small_grid-coefficients_large_grid) < 1e-3*np.linalg.norm(coefficients_large_grid)

@pytest.mark.parametrize("geometry",["cylindrical","cartesian"])
def test_reconstruction_with_and_without_numba(geometry,tmp_path,monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.chdir(tmp_path)
    coefficients             = reconstruct_synthetic_beam(geometry,70e-6,use_numba=False)
    coefficients_numba       = reconstruct_synthetic_beam(geometry,70e-6,use_numba=True )
    np.testing.assert_allclose(coefficients_numba,coefficients,rtol=0.,atol=1e-10*np.amax(np.abs(coefficients)))
