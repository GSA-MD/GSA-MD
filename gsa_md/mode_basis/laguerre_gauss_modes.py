###### Authors: Francesco Massimo, I. Moulanier

###### This module contains the definitions of the LG modes 
###### and the related functions, e.g. mode projection 
###### and reconstruction through mode decomposition

import numpy as np
import scipy.special as sp
import matplotlib.pyplot as plt
import os, sys
from .mode_basis_utilities import whole_grid, normalize_coefficients

plt.ion()

def LG_pl_field_x_r(lambda_0,p,l,dict_mesh,dict_mode_basis,check_total_power_integral=True):
    
    # This function returns the partial LG^{pl} field at plane x, distance r (i.e. only the part not dependent on theta)
    # Note that the result is identical for l and -l
    # p , l    : radial and azimuthal index of the LG mode
    # lambda_0 : carrier wavelength                                    [m]
    # waist_0  : waist at the focal plane of the LG mode               [m]
    # x_focus  : x coordinate of the focal plane                       [m]
    # plane_x_coordinates : x coordinate of the planes where the field is defined [m]
    # r_mesh   : radial mesh where the field is defined, size nr       [m]
    # check_total_power_integral: when True a check on the total power 
    #    on the reconstruction mesh is done. If the total LG integral
    #    over the mesh is not 1 (e.g. the mesh r boundary is too small), 
    #    the base is not orthonormal and the function computing the scalar
    #    product to find the LG coefficients is incorrect.
    
    waist_0               = dict_mode_basis["waist_0"            ]
    x_focus               = dict_mode_basis["x_focus"            ]
    plane_x_coordinates   = dict_mesh      ["plane_x_coordinates"]
    r_mesh                = dict_mesh      ["r_mesh"             ]
    
    # the field will be in the same units of the fluence in the fluence images
    LG_field_at_x_r       = np.zeros((np.size(plane_x_coordinates), np.size(r_mesh)), dtype=complex)
    
    # Rayleigh length [m]
    x_R                   = np.pi*waist_0**2/lambda_0 
    
    # Radial resolution [m]
    dr                    = np.abs(r_mesh[1] - r_mesh[0]) 
    
    for i_plane in range(0,np.size(plane_x_coordinates)):
        
        x                 = plane_x_coordinates [i_plane] - x_focus  # Axial distance from the focal plane
        
        # Avoid division by zero in the computation
        if x == 0:
            w             = waist_0
            R             = np.inf
            Gouy_phase    = np.exp(-1j*0.)
            curved_phase  = np.exp(1j*0.)
        else:
            w             = waist_0 * np.sqrt(1. + (x /x_R)**2)
            R             = x * (1. + (x_R/x)**2)
            Gouy_phase    = np.exp(-1j   * (2*p+abs(l)+1) * np.arctan2(x,x_R) )
            curved_phase  = np.exp(1j*(2.*np.pi/lambda_0)*r_mesh**2 / (2*R)) 
        
        # Compute the complex field using the LG mode formula (only the part dependent on x and r)
        prefactor         = 1./w* np.sqrt( 2 * sp.gamma(p+1) / (np.pi * (sp.gamma(p+ abs(l)+1)))   )
        
        if (dict_mode_basis["LG_mode_type"] == "sinusoidal"):
            if (l==0):
                prefactor *= 1.
            else:
                prefactor *= np.sqrt(2.)
        
        # remember that gamma(n+1) = n! when n is an integer
        radial_component  = sp.eval_genlaguerre(p, abs(l), (2 * r_mesh**2 / w**2)) \
                            * (np.sqrt(2) * r_mesh / w)**abs(l)                    \
                            * np.exp(-r_mesh**2 / w**2)                            
                            
        field             = prefactor * radial_component * Gouy_phase * curved_phase
        
        integral_at_plane = np.sum( np.absolute(field)**2 * r_mesh ) * dr 
        
        # the total integral in circular coordinates of the |field|^2 at each plane should be equal to 1,
        # i.e. int (0->infty) int (0->2pi) |field|^2 dtheta dr = 1
        # the azimuthal integral is equal to 2pi (or pi for sinusoidal LG with |l|>0), so the radial integral must be equal to 1/(2pi)
        # (or 1/pi for sinusoidal LG with |l|>0)
        # This check can be skipped if check_total_power_integral = False, 
        # to enable the definition of LG on arbitrary meshes
        if (check_total_power_integral==True):
            if (dict_mode_basis["LG_mode_type"]=="helical"):
                if (integral_at_plane>1.05/(2*np.pi)) or (integral_at_plane<0.95/(2*np.pi)):
                    print("ERROR: total power at plane ",i_plane," in the x,r part is ",integral_at_plane, ", too far from 1/(2pi)")
                    print("If it is lower than 1, try to choose a larger radius for the mesh or a smaller waist")
                    sys.exit()
            elif (dict_mode_basis["LG_mode_type"]=="sinusoidal"):
                if l==0:
                    if (integral_at_plane>1.05/(2*np.pi)) or (integral_at_plane<0.95/(2*np.pi)):
                        print("ERROR: total power at plane ",i_plane," in the x,r part is ",integral_at_plane, ", too far from 1/(pi/2)")
                        print("If it is lower than 1, try to choose a larger radius for the mesh or a smaller waist")
                        sys.exit()
                else:
                    if (integral_at_plane>1.05/(np.pi)) or (integral_at_plane<0.95/(np.pi)):
                        print("ERROR: total power at plane ",i_plane," in the x,r part is ",integral_at_plane, ", too far from 1/(pi)")
                        print("If it is lower than 1, try to choose a larger radius for the mesh or a smaller waist")
                        sys.exit()    
        
        # Store the field at this plane
        LG_field_at_x_r[i_plane, :] = field
    
    return LG_field_at_x_r

def LG_pl_field_theta(l,dict_mesh,dict_mode_basis,check_total_power_integral=True):
    
    # This function returns the azimuthal part of the LG^{pl} field, at the angle theta.
    # For -l the result is the complex conjugate of the result for l.
    # l          : azimuthal index of the LG mode
    # theta_mesh : theta mesh where the field is defined, size ntheta [rad]
    
    theta_mesh        = dict_mesh["theta_mesh"]
    
    # azimuthal resolution [theta]
    dtheta            = theta_mesh[1] - theta_mesh[0] 
    
    # Store the exp(i*l*theta) part of the LG mode.
    # For the helical LG modes it can be used for both positive and negative l (with conjugation)
    # For the sinusoidal LG modes it can be used to find the cos(l*theta) and sin(l*theta) through the real and imaginary part
    LG_field_at_theta = np.exp(1j * l * theta_mesh)
    
    # the total integral in circular coordinates of the |field|^2 at each plane should be equal to 1,
    # i.e. int (0->infty) int (0->2pi) |field|^2 dtheta dr = 1
    # the azimuthal integral must be equal to 2pi
    if (check_total_power_integral==True):
        integral_at_plane = np.sum( np.absolute(LG_field_at_theta)**2 ) * dtheta
        if (integral_at_plane/(2*np.pi)>1.05) or (integral_at_plane/(2*np.pi)<0.95):
            print("ERROR: total power in the theta part is ",integral_at_plane, ": too far from 2*pi")
            print("Use more sampling points along theta")
            sys.exit()
    
            
    
    return LG_field_at_theta
    
def store_LG_mode_basis_fields(lambda_0,dict_mesh,dict_mode_basis,check_total_power_integral=True):
                                        
    #### Create and store the arrays needed to define the field of the LG modes.
    #### One part depends on p,l,x,r, it will be stored in an array of shape (Max_LG_index_p+1,Max_LG_index_l+1,number_of_planes,nr)
    #### The other part depends on l,theta, it will be stored in an array of shape ((Max_LG_index_l+1, ntheta), dtype=complex)
    #### The full field of the LG^pl mode will be the multiplication of the two parts (the second one conjugated if l<0)

    Max_LG_index_p     = dict_mode_basis["Max_LG_index_p"     ]
    Max_LG_index_l     = dict_mode_basis["Max_LG_index_l"     ]
    plane_x_coordinates= dict_mesh      ["plane_x_coordinates"]
    r_mesh             = dict_mesh      ["r_mesh"             ]
    theta_mesh         = dict_mesh      ["theta_mesh"         ]
    
    nr                 = np.size(r_mesh                       )
    ntheta             = np.size(theta_mesh                   )
    number_of_planes   = np.size(plane_x_coordinates          )
    
    # this is the part dependent on x and r (identical for l and -l, so only the l>=0 are stored)
    LG_fields_at_x_r   = np.zeros((Max_LG_index_p+1,Max_LG_index_l+1,number_of_planes,nr), dtype=complex)
    # this is the part dependent on theta (the equivalent field for -l is the conjugate of the field for l )
    LG_fields_at_theta = np.zeros((Max_LG_index_l+1, ntheta), dtype=complex)
    
    for l in range(0, Max_LG_index_l+1):
        print("Storing LG_fields_at_theta for l = ",l)
        LG_fields_at_theta[l,:] = LG_pl_field_theta(l,dict_mesh,dict_mode_basis,check_total_power_integral=check_total_power_integral)
        for p in range(0, Max_LG_index_p+1):
            print("Storing LG_fields_at_x_r for p,l = ",p,", ",l)
            LG_fields_at_x_r[p,l,:,:] = LG_pl_field_x_r(lambda_0,p,l,dict_mesh,dict_mode_basis,check_total_power_integral=check_total_power_integral)
    print()
    
    # Store the fields used by the GSA-MD
    dict_mode_basis["LG_fields_at_x_r"  ] = LG_fields_at_x_r
    dict_mode_basis["LG_fields_at_theta"] = LG_fields_at_theta  
    
    return dict_mode_basis

def plot_real_part_LG_mode(i_plane,p,l,dict_mesh,dict_mode_basis):
    
    # Plot the real part of the field of the LG^pl mode,
    # for a given plane of index i_plane, in a cartesian and a polar plot.
    
    r_mesh     = dict_mesh["r_mesh"]
    theta_mesh = dict_mesh["theta_mesh"]
    
    if i_plane < 0 or i_plane >= np.size(dict_mesh["plane_x_coordinates"]):
        raise ValueError("Plane index out of range.")
        
    LG_fields_at_x_r      = dict_mode_basis["LG_fields_at_x_r"  ][p,l,i_plane,:]
    field                 = LG_fields_at_x_r[:]
    
    if (dict_mode_basis["LG_mode_type"]=="helical"):
        LG_fields_at_theta    = dict_mode_basis["LG_fields_at_theta"][abs(l),:]
        if (l >=0 ):
            field             = field[:,np.newaxis] *              LG_fields_at_theta[np.newaxis,:]
        else:
            field             = field[:,np.newaxis] * np.conjugate(LG_fields_at_theta[np.newaxis,:])
    elif (dict_mode_basis["LG_mode_type"]=="sinusoidal"):
        LG_fields_at_theta    = dict_mode_basis["LG_fields_at_theta"][abs(l),:]
        if (l >=0 ):
            field             = field[:,np.newaxis] *      np.real(LG_fields_at_theta[np.newaxis,:])
        else:
            field             = field[:,np.newaxis] *      np.imag(LG_fields_at_theta[np.newaxis,:])

    r_meshgrid,theta_meshgrid = np.meshgrid(dict_mesh["r_mesh"],dict_mesh["theta_mesh"],indexing='ij')
    
    # Cartesian plot
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.grid(False)  # Disable the grid explicitly
    #plt.pcolormesh(theta_mesh, r_mesh, np.abs(self.field_at_plane[i_plane, :, :]), shading='auto', cmap='afmhot_r')
    plt.pcolormesh(theta_meshgrid,r_meshgrid,np.real(field), shading='auto', cmap='afmhot_r')
    plt.title('Real part (Polar) - Plane '+str(i_plane)+', p,l = '+str(p)+', '+str(l))
    plt.xlabel('Theta (radians)')
    plt.ylabel('Radius (pixels)')
        
    # Polar plot
    plt.subplot(1, 2, 2, projection='polar')
    plt.grid(False)  # Disable the grid explicitly
    #c = plt.pcolormesh(theta_mesh, r_mesh, np.abs(self.field_at_plane[i_plane, :, :]), shading='auto', cmap='afmhot_r')
    c = plt.pcolormesh(theta_meshgrid,r_meshgrid,np.real(field), shading='auto', cmap='afmhot_r')
    plt.title('Real part (Polar) - Plane '+str(i_plane)+', p,l = '+str(p)+', '+str(l))
        
    plt.tight_layout()
    plt.show()

def project_field_on_LG_modes(field,i_plane,dict_image_preprocessing,dict_mesh,dict_mode_basis,grid_region=whole_grid,normalize=True):
    
    # This function computes C_pl as the integral C_pl = < field(r,theta), LG^pl(i_plane,r,theta) > 
    # where field is a complex field defined on r,theta, on a r_mesh with resolution dr, azimuthal resolution dtheta.
    # The field is given only in the points of grid_region. If normalize = True, the coefficients are normalized to the energy at the reference plane

    region_r, region_theta = grid_region
    r_mesh                 = dict_mesh               ["r_mesh"                ]
    theta_mesh             = dict_mesh               ["theta_mesh"            ]
    
    dr                     = r_mesh    [1]-r_mesh    [0]
    dtheta                 = theta_mesh[1]-theta_mesh[0]
    
    # Compute the coefficients as scalar product with the LG modes
    if dict_mode_basis.get("use_numba",False):
        from .mode_basis_numba import compute_LG_coefficients_numba
        LG_radial_part, LG_azimuthal_part = LG_radial_and_azimuthal_parts_at_plane(i_plane,dict_mode_basis,grid_region)
        Coeffs_LG_pl       = compute_LG_coefficients_numba(field,LG_radial_part,LG_azimuthal_part,dtheta,r_mesh[region_r],dr)
    else:
        LG_fields_at_r     = dict_mode_basis["LG_fields_at_x_r"][:,:,i_plane,region_r]
        LG_azimuthal_part  = LG_azimuthal_part_all_modes(dict_mode_basis)[:,region_theta]
        Coeffs_LG_pl       = compute_LG_coefficients(field,LG_fields_at_r,LG_azimuthal_part,dtheta,r_mesh[region_r],dr)

    if normalize:
        Coeffs_LG_pl       = normalize_coefficients(Coeffs_LG_pl,dict_image_preprocessing["energy_reference_plane"])
    
    return Coeffs_LG_pl

def LG_azimuthal_part_all_modes(dict_mode_basis):

    # This function returns the part of the LG modes dependent on theta, shape (2*Max_LG_index_l+1,ntheta),
    # for all the azimuthal modes and with the same ordering used for the coefficients:
    # first l = 0,1,...,Max_LG_index_l, then l = -1,-2,...,-Max_LG_index_l for the helical modes;
    # first cos(l*theta) with l = 0,1,...,Max_LG_index_l, then sin(l*theta) with l = 1,2,...,Max_LG_index_l for the sinusoidal modes.

    LG_fields_at_theta     = dict_mode_basis["LG_fields_at_theta"]

    if (dict_mode_basis["LG_mode_type"]=="helical"):
        # the azimuthal part for -l is the conjugate of the azimuthal part for l
        LG_azimuthal_part  = np.vstack([LG_fields_at_theta,np.conjugate(LG_fields_at_theta[1:,:])])
    elif (dict_mode_basis["LG_mode_type"]=="sinusoidal"):
        LG_azimuthal_part  = np.vstack([np.real(LG_fields_at_theta),np.imag(LG_fields_at_theta[1:,:])])

    return LG_azimuthal_part

def LG_radial_and_azimuthal_parts_at_plane(i_plane,dict_mode_basis,grid_region=whole_grid):

    # This function returns the two parts whose product is the LG^{pl} field at the plane i_plane,
    # in the points of grid_region and for all the azimuthal modes, with the ordering described in LG_azimuthal_part_all_modes.
    # LG_radial_part    : part dependent on r    , shape (Max_LG_index_p+1,2*Max_LG_index_l+1,nr)
    # LG_azimuthal_part : part dependent on theta, shape (2*Max_LG_index_l+1,ntheta)
    
    Max_LG_index_l         = dict_mode_basis["Max_LG_index_l"    ]
    region_r, region_theta = grid_region

    # the radial part only depends on p,|l|
    abs_l                  = np.hstack([np.arange(0,Max_LG_index_l+1),np.arange(1,Max_LG_index_l+1)])
    LG_radial_part         = dict_mode_basis["LG_fields_at_x_r"  ][:,:,i_plane,region_r][:,abs_l,:]
    LG_azimuthal_part      = LG_azimuthal_part_all_modes(dict_mode_basis)[:,region_theta]

    return LG_radial_part, LG_azimuthal_part

# In the next functions, LG_fields_at_r is the part of the LG modes dependent on r, shape (Max_LG_index_p+1,Max_LG_index_l+1,nr).
# It only depends on p,|l|, so the operations on r are done first for the azimuthal modes of index 0,1,...,Max_LG_index_l,
# then for the others using LG_fields_at_r[:,1:,:]. In this way the modes are not copied.

def compute_LG_coefficients(field,LG_fields_at_r,LG_azimuthal_part,dtheta,r_mesh,dr):
    # Since the LG^{pl} field is the product of a radial part and an azimuthal part, the integral over r,theta
    # is computed in two steps: first the integral over theta for each l, then the integral over r for each p,l
    field_integrated_along_theta = np.dot(field,np.conjugate(LG_azimuthal_part).T) * dtheta              # shape (nr,2*Max_LG_index_l+1)
    # The integral along r of conjugate(LG)*integrand is computed as the conjugate of the integral of LG*conjugate(integrand),
    # because the integrand is a much smaller array than the one with the modes
    conjugate_integrand_along_r  = np.conjugate(field_integrated_along_theta * r_mesh[:,np.newaxis] * dr)
    number_of_abs_l              = LG_fields_at_r.shape[1]
    Coeffs_LG_pl                 = np.conjugate(np.hstack([
                                     np.einsum("plr,rl->pl",LG_fields_at_r        ,conjugate_integrand_along_r[:,:number_of_abs_l],optimize=True),
                                     np.einsum("plr,rl->pl",LG_fields_at_r[:,1:,:],conjugate_integrand_along_r[:,number_of_abs_l:],optimize=True)]))

    return Coeffs_LG_pl

def LG_reconstruct_field_at_plane(Coeffs_LG_pl,i_plane,dict_mode_basis,grid_region=whole_grid):

    # This function computes E(i_plane,r,theta) = sum_{pl} [ C_pl * LG^{pl}(i_plane,r,theta) ] in the points of grid_region
    region_r, region_theta = grid_region

    if dict_mode_basis.get("use_numba",False):
        from .mode_basis_numba import reconstruct_LG_E_numba
        LG_radial_part, LG_azimuthal_part = LG_radial_and_azimuthal_parts_at_plane(i_plane,dict_mode_basis,grid_region)
        E = reconstruct_LG_E_numba(Coeffs_LG_pl,LG_radial_part,LG_azimuthal_part)
    else:
        LG_fields_at_r    = dict_mode_basis["LG_fields_at_x_r"][:,:,i_plane,region_r]
        LG_azimuthal_part = LG_azimuthal_part_all_modes(dict_mode_basis)[:,region_theta]
        E = reconstruct_LG_E(Coeffs_LG_pl,LG_fields_at_r,LG_azimuthal_part)
    
    return E

def reconstruct_LG_E(Coeffs_LG_pl,LG_fields_at_r,LG_azimuthal_part):
    # Since the LG^{pl} field is the product of a radial part and an azimuthal part, the sum over the modes
    # is computed in two steps: first the sum over p for each r,l, then the sum over l for each r,theta
    number_of_abs_l = LG_fields_at_r.shape[1]
    sum_over_p      = np.hstack([
                        np.einsum("pl,plr->rl",Coeffs_LG_pl[:,:number_of_abs_l],LG_fields_at_r        ,optimize=True),
                        np.einsum("pl,plr->rl",Coeffs_LG_pl[:,number_of_abs_l:],LG_fields_at_r[:,1:,:],optimize=True)])     # shape (nr,2*Max_LG_index_l+1)
    E               = np.dot(sum_over_p,LG_azimuthal_part)                                                                  # shape (nr,ntheta)
    
    return E
