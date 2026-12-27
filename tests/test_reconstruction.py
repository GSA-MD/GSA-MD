###### Test of a complete workflow (preprocessing, GSA-MD reconstruction, plots) with the example of the repository.
###### Fewer iterations and points along theta than in the example are used, to reduce the computing time.

import os
import numpy as np
import pytest
import matplotlib.pyplot as plt
from gsa_md.image_preprocessing  import *
from gsa_md.field_reconstruction import *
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
