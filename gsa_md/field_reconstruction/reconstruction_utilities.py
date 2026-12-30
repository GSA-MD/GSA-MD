###### Authors: I. Moulanier, F. Massimo

###### This module contains some utilities for the GSA reconstruction

import numpy as np
import os,sys
from scipy import signal
from ..mode_basis import whole_grid
#from numba import njit


def check_GSA_inputs(dict_image_preprocessing,dict_GSA):
    
    # Check the inputs of the field reconstruction
    if "use_Mode_Decomposition" not in dict_GSA.keys():
        print("Error: the boolean flag dict_GSA['use_Mode_Decomposition'] must be set.")
        sys.exit()
    
    if (dict_GSA["use_Mode_Decomposition"] == False) and (dict_image_preprocessing["geometry"]=="cylindrical"):
        print("Error: GSA without mode decomposition is implemented only in cartesian geometry")
        sys.exit()
        
    if "lambda_0" not in dict_GSA.keys():
        print("Error: the boolean flag dict_GSA['lambda_0'] must be set.")
        sys.exit()
    
    if "N_iterations" not in dict_GSA.keys():
        print("Error: the boolean flag dict_GSA['N_iterations'] must be set.")
        sys.exit()
        
    if "iterations_between_outputs" not in dict_GSA.keys():
        print("Error: the boolean flag dict_GSA['iterations_between_outputs'] must be set.")
        sys.exit()
        
    if "use_initial_Gaussian_phase" not in dict_GSA.keys():
        dict_GSA["use_initial_Gaussian_phase"] = False

    if dict_GSA["use_Mode_Decomposition"] == False:
        if "propagator" not in dict_GSA.keys():
            dict_GSA["propagator"] = "Fresnel"
        if dict_GSA["propagator"] not in ["Fresnel","angular_spectrum"]:
            print("Error: dict_GSA['propagator'] must be either 'Fresnel' or 'angular_spectrum'.")
            sys.exit()

    # Print the inputs of the field reconstruction
    
    print("Parameters for field reconstruction:")
    print("- lambda_0                           : ",dict_GSA["lambda_0"                  ]," m")
    print("- use_Mode_Decomposition             : ",dict_GSA["use_Mode_Decomposition"    ])
    print("- N_iterations                       : ",dict_GSA["N_iterations"              ])
    print("- iterations_between_outputs         : ",dict_GSA["iterations_between_outputs"])
    print("- use_initial_Gaussian_phase         : ",dict_GSA["use_initial_Gaussian_phase"])
    if dict_GSA["use_Mode_Decomposition"] == False:
        print("- propagator                         : ",dict_GSA["propagator"])
    print("\n")
        
    return dict_GSA
    
def compute_experimental_field_amplitudes(dict_image_preprocessing,dict_GSA):
    
    if dict_image_preprocessing["geometry"] == "cylindrical":
        field_amplitude_exp           = np.sqrt(dict_image_preprocessing["fluence_exp_images_circular"])
    else:
        field_amplitude_exp           = np.sqrt(dict_image_preprocessing["fluence_exp_images_cartesian"])
    
    dict_GSA["field_amplitude_exp "]  = field_amplitude_exp 
    
    return dict_GSA

def gaussian_phase(dict_image_preprocessing,dict_mesh,dict_GSA):
    
    if dict_GSA["use_initial_Gaussian_phase"] == True:
        
        print("Generating Gaussian phase for the first iteration at the first plane")
        # defines the parabolic phase [in radians] of a gaussian beam at x = plane_x_coordinates[0]
        # using the same lambda_0, waist_0 and mesh used to define the mode basis

        plane_x_coordinates     = dict_mesh      ["plane_x_coordinates"]
        lambda_0                = dict_GSA       ["lambda_0"           ]
    
        if dict_GSA["use_Mode_Decomposition"] == True: 
            # use the same waist and focal plane of the modes
            dict_mode_basis     = dict_GSA       ["dict_mode_basis"    ]
            waist_0             = dict_mode_basis["waist_0"            ]
            x_focus             = dict_mode_basis["x_focus"            ]
            first_plane_index   = 0
            print("  using the same waist_0 and x_focus of the mode basis")
        else:
            number_of_planes    = np.size(plane_x_coordinates)
            ref_plane_index     = dict_image_preprocessing["index_reference_plane"]
            plane_indices_GSA_loop  = [i_plane for i_plane in range(0,number_of_planes)]
            plane_indices_GSA_loop.remove(ref_plane_index)
            first_plane_index   = plane_indices_GSA_loop[0]
            x_focus             = plane_x_coordinates[ref_plane_index]
        
        # use the waist provided by the user and use the reference plane as focal plane
            if "waist_gaussian_beam_phase" not in dict_GSA.keys():
                print("Error: you need to provide a dict_GSA['waist_gaussian_beam_phase']")
                sys.exit()
            else:
                waist_0         = dict_GSA       ["waist_gaussian_beam_phase"]
                x_focus         = plane_x_coordinates[dict_image_preprocessing["index_reference_plane"]]
                print("using the dict_GSA['waist_gaussian_beam_phase'] and the reference plane position as x_focus")
    
        k0                      = 2.*np.pi/lambda_0
        x_R                     = np.pi/lambda_0 * (waist_0)**2                           # Rayleigh length [m]
        Delta_x_ov_x_R          = (plane_x_coordinates[first_plane_index]-x_focus)/x_R    # (x-x_focus) / x_R             
        RadCurl                 = x_R*(Delta_x_ov_x_R + 1/Delta_x_ov_x_R)                 # curvature radius of a Gaussian wavefront [m]
    
        if dict_image_preprocessing["geometry"] == "cylindrical":
            r_mesh                      = dict_mesh["r_mesh"    ]
            theta_mesh                  = dict_mesh["theta_mesh"]
            initial_gaussian_beam_phase = np.zeros((r_mesh.size, theta_mesh.size))
            for itheta in range(theta_mesh.size):
                initial_gaussian_beam_phase[:, itheta] = k0*np.square(r_mesh)/(2*RadCurl)
        else:
            y_mesh                      = dict_mesh["y_mesh"]
            z_mesh                      = dict_mesh["z_mesh"]
            ny                          = np.size(y_mesh)
            nz                          = np.size(z_mesh)         
            y2_mesh                     = np.square(y_mesh[:,np.newaxis]*np.ones(shape=(ny,nz)))
            z2_mesh                     = np.square(z_mesh[np.newaxis,:]*np.ones(shape=(ny,nz)))
            initial_gaussian_beam_phase = k0*(y2_mesh+z2_mesh)/(2*RadCurl)  
    
    else:
        
        # just a phase equal to zero
        if dict_image_preprocessing["geometry"] == "cylindrical":
            initial_gaussian_beam_phase = np.zeros_like(dict_image_preprocessing["fluence_exp_images_circular"][0,:,:])
        else:
            initial_gaussian_beam_phase = np.zeros_like(dict_image_preprocessing["fluence_exp_images_cartesian"][0,:,:])
    
    print()        
    dict_GSA["initial_gaussian_beam_phase"] = initial_gaussian_beam_phase
    
    return dict_GSA  
    
def compute_delta(E_reconstructed_this_plane,field_amplitude_exp_this_plane,dict_image_preprocessing,i_plane=None,grid_region=whole_grid):

    # Compute delta, which quantifies how far the amplitude of the reconstructed field is from the experimental one.
    # The field with corrected amplitude is E_reconstructed*exp(delta). This correction significantly accelerates the convergence
    # See Y. Wu et al, Optics Express 29, 2, 1412-1427 (2021) https://doi.org/10.1364/OE.413723
    
    # To compute errors, a boolean mask called inside_r_max will be used, 
    # which is False where the distance from origin is larger than r_max 
    # If the plane index i_plane is provided, the mask inside_r_max_and_measured of that plane is used instead,
    # which is False also where the image was not measured (see allow_partially_measured_planes):
    # no amplitude correction is applied in those points.
    # The two fields are given only in the points of grid_region (by default the whole grid)
    if (i_plane is None) or ("inside_r_max_and_measured" not in dict_image_preprocessing.keys()):
        mask_amplitude_correction                    = dict_image_preprocessing["inside_r_max"][grid_region]
    else:
        mask_amplitude_correction                    = dict_image_preprocessing["inside_r_max_and_measured"][i_plane][grid_region]
    delta                                            = np.square(field_amplitude_exp_this_plane) - np.square(np.abs(E_reconstructed_this_plane))
    # delta                                            = np.zeros_like(field_amplitude_exp_this_plane)
    # delta                                            = compute_delta_numba(delta,field_amplitude_exp_this_plane,E_reconstructed_this_plane)
    delta                                           /= np.amax(field_amplitude_exp_this_plane)**2  
    delta[~mask_amplitude_correction]                = 0.  # how should we treat these points out of rmax?    #-np.inf # this will give np.exp(delta)=0 in these points

    return delta

def correct_field_amplitude(E_reconstructed_this_plane,field_amplitude_exp_this_plane,dict_image_preprocessing,i_plane=None):

    # Correct the reconstructed field depending on how far its amplitude is from the experimental one
    delta                                            = compute_delta(E_reconstructed_this_plane,field_amplitude_exp_this_plane,dict_image_preprocessing,i_plane)

    # this step is different from the corresponding one in I. Moulanier's paper on JOSAB (that was done to improve convergence too)
    # it is done on the reconstructed field 
    # and not on the amplitude of the experimental field multiplied by the phase of the reconstructed field
    E_corrected                                      = E_reconstructed_this_plane * np.exp(delta) 
    # E_corrected                                      = np.zeros_like(E_reconstructed_this_plane)
    # E_corrected                                      = correct_field_numba(E_corrected,E_reconstructed_this_plane,delta)
    
    # this line is the same approach as I. Moulanier's paper on JOSAB
    #E_corrected  = field_amplitude_exp_this_plane * np.exp(1j*np.angle(E_reconstructed_this_plane)) * np.exp(delta)
    
    return E_corrected

# @njit(parallel=False)    
# def compute_delta_numba(delta,field_amplitude_exp_this_plane,E_reconstructed_this_plane):
#     for index_0 in range(field_amplitude_exp_this_plane.shape[0]):
#         for index_1 in range(field_amplitude_exp_this_plane.shape[1]):
#             delta[index_0,index_1] = field_amplitude_exp_this_plane[index_0,index_1]-np.abs(E_reconstructed_this_plane[index_0,index_1])
#     return delta
# 
# @njit(parallel=False)    
# def correct_field_numba(E_corrected,E_reconstructed_this_plane,delta):
#     for index_0 in range(E_corrected.shape[0]):
#         for index_1 in range(E_corrected.shape[1]):
#             E_corrected[index_0,index_1] = E_reconstructed_this_plane[index_0,index_1] * np.exp(delta[index_0,index_1])
#     return E_corrected


def initialize_propagator(dict_mesh,dict_GSA):

    # Store the arrays needed by the function propagate_field:
    # - spatial_frequencies_y, spatial_frequencies_z : spatial frequencies of the discrete Fourier transform [1/m]
    # - propagator_phase_ov_distance                 : phase of the propagator divided by the propagation distance [rad/m]
    # - propagating_frequencies                      : False for the spatial frequencies larger than 1/lambda_0 (evanescent waves)

    y_mesh                      = dict_mesh["y_mesh"  ]
    z_mesh                      = dict_mesh["z_mesh"  ]
    lambda_0                    = dict_GSA ["lambda_0"]

    spatial_frequencies_y       = np.fft.fftfreq(np.size(y_mesh),d=y_mesh[1]-y_mesh[0])
    spatial_frequencies_z       = np.fft.fftfreq(np.size(z_mesh),d=z_mesh[1]-z_mesh[0])

    fy2_plus_fz2                = np.square(spatial_frequencies_y[:,np.newaxis]) + np.square(spatial_frequencies_z[np.newaxis,:])
    propagating_frequencies     = fy2_plus_fz2 < (1./lambda_0)**2

    if dict_GSA["propagator"] == "angular_spectrum":
        # 2*pi*sqrt(1/lambda_0**2-fy**2-fz**2), without paraxial approximation
        propagator_phase_ov_distance = 2*np.pi*np.sqrt(np.maximum((1./lambda_0)**2-fy2_plus_fz2,0.))
    else:
        # Fresnel propagator, i.e. paraxial approximation of the angular spectrum propagator.
        # It corresponds to the Fourier Transform of the Fresnel impulse response. Adapted from
        # https://github.com/openUC2/UC2-GIT/blob/master/WORKSHOP/INLINE-HOLOGRAMM/PYTHON/FresnelPropagator.py
        # from the UC2 - Open and Modular Optical Toolbox (https://github.com/openUC2/UC2-GIT/tree/master)
        # https://doi.org/10.5281/zenodo.4041339
        propagator_phase_ov_distance = 2*np.pi/lambda_0 - np.pi*lambda_0*fy2_plus_fz2

    dict_GSA["spatial_frequencies_y"       ] = spatial_frequencies_y
    dict_GSA["spatial_frequencies_z"       ] = spatial_frequencies_z
    dict_GSA["propagating_frequencies"     ] = propagating_frequencies
    dict_GSA["propagator_phase_ov_distance"] = propagator_phase_ov_distance

    return dict_GSA

def anti_aliasing_window(distance,dict_mesh,dict_GSA):

    # This function returns a boolean array, False for the spatial frequencies removed during the propagation.
    # The phase of the propagator must change by less than pi between two adjacent spatial frequencies,
    # which are separated by 1/Ly and 1/Lz, where Ly and Lz are the sizes of the grid.
    # The frequencies not satisfying this condition represent waves that would leave the grid
    # and enter again from the opposite side. See K. Matsushima and T. Shimobaba,
    # Optics Express 17, 22, 19662-19673 (2009) https://doi.org/10.1364/OE.17.019662

    y_mesh = dict_mesh["y_mesh"]
    z_mesh = dict_mesh["z_mesh"]
    Ly     = np.size(y_mesh)*(y_mesh[1]-y_mesh[0])
    Lz     = np.size(z_mesh)*(z_mesh[1]-z_mesh[0])

    # sqrt(1/lambda_0**2-fy**2-fz**2) for the angular spectrum propagator, 1/lambda_0 for the Fresnel propagator
    if dict_GSA["propagator"] == "angular_spectrum":
        longitudinal_frequency = dict_GSA["propagator_phase_ov_distance"]/(2*np.pi)
    else:
        longitudinal_frequency = 1./dict_GSA["lambda_0"]

    window  = dict_GSA["propagating_frequencies"].copy()
    window &= 2*np.abs(distance*dict_GSA["spatial_frequencies_y"][:,np.newaxis]) <= Ly*longitudinal_frequency
    window &= 2*np.abs(distance*dict_GSA["spatial_frequencies_z"][np.newaxis,:]) <= Lz*longitudinal_frequency

    return window

def propagate_field(E,distance,dict_mesh,dict_GSA):

    # Propagate the field E by the given distance, through IFFT[FFT[E]*propagator].
    # A negative distance corresponds to a back-propagation.
    propagator = np.exp(1j*dict_GSA["propagator_phase_ov_distance"]*distance)*anti_aliasing_window(distance,dict_mesh,dict_GSA)

    return np.fft.ifft2(np.fft.fft2(E)*propagator)
