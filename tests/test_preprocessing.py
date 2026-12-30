###### Tests of the preprocessing of the fluence images, with a Gaussian fluence that has different widths along y and z.

import numpy as np
import pytest
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt
from gsa_md.image_preprocessing  import *
from gsa_md.field_reconstruction import *
from gsa_md.plot_utilities       import *

length_per_pixel = 0.5e-6  # [m]
half_width_y     = 10e-6   # [m] half width at 1/e^2 of the peak
half_width_z     = 16e-6   # [m] half width at 1/e^2 of the peak

def create_inputs(geometry,number_of_pixels_y,number_of_pixels_z):
    y_center                 = 0.5*(number_of_pixels_y-1)*length_per_pixel
    z_center                 = 0.5*(number_of_pixels_z-1)*length_per_pixel
    y_mesh,z_mesh            = np.meshgrid(np.arange(number_of_pixels_y)*length_per_pixel-y_center,
                                           np.arange(number_of_pixels_z)*length_per_pixel-z_center,indexing="ij")
    fluence_image            = np.exp(-2*(y_mesh/half_width_y)**2-2*(z_mesh/half_width_z)**2)
    dict_image_preprocessing = {
                                "geometry"                : geometry,
                                "input_fluence_images"    : np.array([fluence_image,fluence_image]),
                                "length_per_pixel"        : length_per_pixel,
                                "y0_at_planes"            : np.array([y_center,y_center]),
                                "z0_at_planes"            : np.array([z_center,z_center]),
                                "threshold"               : 1e-6,
                                "median_filter_size"      : 0,
                                "r_max_coordinate_change" : 45e-6,
                                "index_reference_plane"   : 0
                               }
    dict_mesh                = {"plane_x_coordinates" : np.array([0.,1e-5])}
    dict_GSA                 = {
                                "lambda_0"                   : 0.8e-6,
                                "N_iterations"               : 2,
                                "iterations_between_outputs" : 1,
                                "use_Mode_Decomposition"     : True,
                                "use_initial_Gaussian_phase" : False,
                                "dict_mode_basis"            : {"waist_0": 13e-6,"x_focus": 0.}
                               }
    if geometry=="cylindrical":
        dict_mesh["nr_converted_image"] = 120
        dict_mesh["ntheta"            ] = 36
        dict_GSA ["dict_mode_basis"   ].update({"Max_LG_index_p": 2,"Max_LG_index_l": 2,"LG_mode_type": "helical"})
    else:
        dict_mesh["ny_converted_image"] = number_of_pixels_y+10
        dict_mesh["nz_converted_image"] = number_of_pixels_z+10
        dict_GSA ["dict_mode_basis"   ].update({"Max_HG_index_m": 2,"Max_HG_index_n": 2})
    return dict_image_preprocessing,dict_mesh,dict_GSA

def compute_half_width(fluence):
    # half of the length where the fluence is larger than peak/e^2
    return 0.5*length_per_pixel*np.sum(fluence>np.amax(fluence)*np.exp(-2))

# the images can have an even or odd number of pixels, also different along y and z
@pytest.mark.parametrize("number_of_pixels_y,number_of_pixels_z",[(200,200),(201,201),(200,201),(201,200),(200,220)])
@pytest.mark.parametrize("geometry",["cylindrical","cartesian"])
def test_lineouts_and_plots_with_even_and_odd_number_of_pixels(geometry,number_of_pixels_y,number_of_pixels_z,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    dict_image_preprocessing,dict_mesh,dict_GSA = create_inputs(geometry,number_of_pixels_y,number_of_pixels_z)
    dict_image_preprocessing,dict_mesh          = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    dict_GSA                                    = field_reconstruction_GSA(dict_image_preprocessing,dict_mesh,dict_GSA)
    for i_plane in range(2):
        assert compute_half_width(dict_GSA["fluence_exp_cartesian_axis_y"][i_plane]) == pytest.approx(half_width_y,abs=length_per_pixel)
        assert compute_half_width(dict_GSA["fluence_exp_cartesian_axis_z"][i_plane]) == pytest.approx(half_width_z,abs=length_per_pixel)

    # check that the plot functions run without errors
    max_radius_for_plot = 40e-6
    plot_diffraction(dict_image_preprocessing,dict_mesh,dict_GSA)
    plot_lineouts(dict_image_preprocessing,dict_mesh,dict_GSA,max_radius_for_plot,orientation="horizontal")
    plots_reconstructed_fluence(dict_image_preprocessing,dict_mesh,dict_GSA,max_radius_for_plot,
                                relative_vmin=0,relative_vmax=0.7,polar_plot_shading="nearest")
    subplots_reconstructed_fluence(dict_image_preprocessing,dict_mesh,dict_GSA,max_radius_for_plot,
                                   relative_vmin=0,relative_vmax=0.7)
    plt.close("all")

# the centers can be given as lists or arrays, and must be used without changes
@pytest.mark.parametrize("type_of_centers",[list,np.array])
def test_centers_provided_by_user(type_of_centers,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    dict_image_preprocessing,dict_mesh,_     = create_inputs("cylindrical",200,200)
    y0_at_planes                             = [49e-6,50e-6]
    z0_at_planes                             = [51e-6,48e-6]
    dict_image_preprocessing["y0_at_planes"] = type_of_centers(y0_at_planes)
    dict_image_preprocessing["z0_at_planes"] = type_of_centers(z0_at_planes)
    dict_image_preprocessing,_               = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    np.testing.assert_array_equal(dict_image_preprocessing["y0_at_planes"],y0_at_planes)
    np.testing.assert_array_equal(dict_image_preprocessing["z0_at_planes"],z0_at_planes)

# without centers provided by the user, the maximum of each image is used
def test_centers_from_maximum_of_images(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    dict_image_preprocessing,dict_mesh,_     = create_inputs("cylindrical",201,201)
    del dict_image_preprocessing["y0_at_planes"],dict_image_preprocessing["z0_at_planes"]
    dict_image_preprocessing,_               = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    np.testing.assert_allclose(dict_image_preprocessing["y0_at_planes"],[50e-6,50e-6])
    np.testing.assert_allclose(dict_image_preprocessing["z0_at_planes"],[50e-6,50e-6])

# the saved files must allow to perform another reconstruction, or to repeat the preprocessing with different parameters
@pytest.mark.parametrize("geometry",["cylindrical","cartesian"])
def test_saved_files_can_be_used_again(geometry,tmp_path,monkeypatch):
    (tmp_path/"first_run" ).mkdir()
    (tmp_path/"second_run").mkdir()
    monkeypatch.chdir(tmp_path/"first_run")
    dict_image_preprocessing,dict_mesh,dict_GSA = create_inputs(geometry,200,200)
    dict_image_preprocessing,dict_mesh          = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    saved_dict_image_preprocessing              = np.load("outputs/dict_image_preprocessing.npy",allow_pickle=True).item()
    saved_dict_mesh                             = np.load("outputs/dict_mesh.npy"               ,allow_pickle=True).item()

    # same reconstruction with the dictionaries in memory and with the saved ones
    dict_GSA_from_saved_files                   = create_inputs(geometry,200,200)[2]
    dict_GSA                                    = field_reconstruction_GSA(dict_image_preprocessing      ,dict_mesh      ,dict_GSA                 )
    dict_GSA_from_saved_files                   = field_reconstruction_GSA(saved_dict_image_preprocessing,saved_dict_mesh,dict_GSA_from_saved_files)
    np.testing.assert_array_equal(dict_GSA_from_saved_files["error_fit"],dict_GSA["error_fit"])

    # new preprocessing with a smaller maximum radius
    monkeypatch.chdir(tmp_path/"second_run")
    saved_dict_image_preprocessing["r_max_coordinate_change"] = 30e-6
    new_dict_image_preprocessing,new_dict_mesh  = process_input_fluence_images(saved_dict_image_preprocessing,saved_dict_mesh)
    assert new_dict_image_preprocessing["r_max_effective"] == pytest.approx(30e-6)

@pytest.mark.parametrize("median_filter_size",[0,1,4])
def test_median_filter(median_filter_size,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    dict_image_preprocessing,dict_mesh,_ = create_inputs("cylindrical",200,200)
    # different noise in each image
    random_generator                     = np.random.default_rng(0)
    input_fluence_images                 = dict_image_preprocessing["input_fluence_images"]+random_generator.uniform(0.,0.01,size=(2,200,200))
    dict_image_preprocessing.update({"input_fluence_images": input_fluence_images,"median_filter_size": median_filter_size})
    dict_image_preprocessing,_           = process_input_fluence_images(dict_image_preprocessing,dict_mesh)
    for i_plane in range(2):
        expected_image                   = input_fluence_images[i_plane]
        if median_filter_size>1:
            expected_image               = median_filter(expected_image,size=median_filter_size)
        expected_image                   = expected_image-np.amin(expected_image)
        expected_image[expected_image<dict_image_preprocessing["threshold"]] = 0.
        np.testing.assert_array_equal(dict_image_preprocessing["filtered_images_no_background_noise"][i_plane],expected_image)
