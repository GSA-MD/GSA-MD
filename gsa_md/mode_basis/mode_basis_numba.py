###### Authors: I. Moulanier, F. Massimo

###### This module contains the versions of the mode projection and field reconstruction
###### parallelized with numba, used only if dict_mode_basis["use_numba"] = True.
###### It is imported only in that case, therefore numba is an optional dependency.
###### As in the versions using matrix products, the sums over the two transverse coordinates
###### (or over the two mode indices) are computed one after the other

import numpy as np
from numba import njit,prange

@njit(parallel=True)
def compute_HG_coefficients_numba(energy_reference_plane,field,HG_m_fields_at_x,HG_n_fields_at_x,dy,dz):
    number_of_m_indices, ny  = HG_m_fields_at_x.shape
    number_of_n_indices, nz  = HG_n_fields_at_x.shape
    field_integrated_along_z = np.zeros((ny,number_of_n_indices),dtype=np.complex128)
    Coeffs_HG_mn             = np.zeros((number_of_m_indices,number_of_n_indices),dtype=np.complex128)

    # using prange only for independent loop iterations to avoid race conditions
    for i_y in prange(ny):
        for n in range(number_of_n_indices):
            sum_over_z = 0.0+0.0j
            for i_z in range(nz):
                sum_over_z += field[i_y,i_z]*np.conjugate(HG_n_fields_at_x[n,i_z])
            field_integrated_along_z[i_y,n] = sum_over_z*dz

    for m in prange(number_of_m_indices):
        for i_y in range(ny):
            for n in range(number_of_n_indices):
                Coeffs_HG_mn[m,n] += np.conjugate(HG_m_fields_at_x[m,i_y])*field_integrated_along_z[i_y,n]*dy

    # Normalize the coefficients
    mode_energy_sum          = np.sum(np.square(np.abs(Coeffs_HG_mn)))
    return Coeffs_HG_mn*np.sqrt(energy_reference_plane/mode_energy_sum)

@njit(parallel=True)
def reconstruct_HG_E_numba(Coeffs_HG_mn,HG_m_fields_at_x,HG_n_fields_at_x):
    number_of_m_indices, ny  = HG_m_fields_at_x.shape
    number_of_n_indices, nz  = HG_n_fields_at_x.shape
    E                        = np.zeros((ny,nz),dtype=np.complex128)

    for i_y in prange(ny):
        for n in range(number_of_n_indices):
            sum_over_m = 0.0+0.0j
            for m in range(number_of_m_indices):
                sum_over_m += Coeffs_HG_mn[m,n]*HG_m_fields_at_x[m,i_y]
            for i_z in range(nz):
                E[i_y,i_z] += sum_over_m*HG_n_fields_at_x[n,i_z]

    return E

@njit(parallel=True)
def compute_LG_coefficients_numba(energy_reference_plane,field,LG_radial_part,LG_azimuthal_part,dtheta,r_mesh,dr):
    number_of_p_indices, number_of_azimuthal_modes, nr = LG_radial_part.shape
    ntheta                       = LG_azimuthal_part.shape[1]
    field_integrated_along_theta = np.zeros((nr,number_of_azimuthal_modes),dtype=np.complex128)
    Coeffs_LG_pl                 = np.zeros((number_of_p_indices,number_of_azimuthal_modes),dtype=np.complex128)

    # using prange only for independent loop iterations to avoid race conditions
    for i_r in prange(nr):
        for l_index in range(number_of_azimuthal_modes):
            sum_over_theta = 0.0+0.0j
            for i_theta in range(ntheta):
                sum_over_theta += field[i_r,i_theta]*np.conjugate(LG_azimuthal_part[l_index,i_theta])
            field_integrated_along_theta[i_r,l_index] = sum_over_theta*dtheta

    for p in prange(number_of_p_indices):
        for l_index in range(number_of_azimuthal_modes):
            sum_over_r = 0.0+0.0j
            for i_r in range(nr):
                sum_over_r += np.conjugate(LG_radial_part[p,l_index,i_r])*field_integrated_along_theta[i_r,l_index]*r_mesh[i_r]*dr
            Coeffs_LG_pl[p,l_index] = sum_over_r

    # Normalize the coefficients
    mode_energy_sum              = np.sum(np.square(np.abs(Coeffs_LG_pl)))
    return Coeffs_LG_pl*np.sqrt(energy_reference_plane/mode_energy_sum)

@njit(parallel=True)
def reconstruct_LG_E_numba(Coeffs_LG_pl,LG_radial_part,LG_azimuthal_part):
    number_of_p_indices, number_of_azimuthal_modes, nr = LG_radial_part.shape
    ntheta = LG_azimuthal_part.shape[1]
    E      = np.zeros((nr,ntheta),dtype=np.complex128)

    for i_r in prange(nr):
        for l_index in range(number_of_azimuthal_modes):
            sum_over_p = 0.0+0.0j
            for p in range(number_of_p_indices):
                sum_over_p += Coeffs_LG_pl[p,l_index]*LG_radial_part[p,l_index,i_r]
            for i_theta in range(ntheta):
                E[i_r,i_theta] += sum_over_p*LG_azimuthal_part[l_index,i_theta]

    return E
