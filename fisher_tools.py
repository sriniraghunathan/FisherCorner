import numpy as np, sys, os, copy, scipy as sc, pandas as pd
from astropy import constants as const
from astropy import units as u, cosmology
from astropy import coordinates as coord
import copy
import astropy
from pylab import *

__all__ = [
    'get_param_dict',
    'get_nl',
    'fix_params',
    'add_prior',
    'combine_fisher',
    'get_knox_errors_parent',
    'get_knox_errors',
    'get_sigma_of_a_parameter',
    'set_cosmo',
    'get_distance_modulus',
    'get_distance_modulus_derivatives',
    'set_camb',
    'get_camb_cl',
    'get_camb_cl_and_derivatives',
    'get_sne_distance_modulus_fisher',
    'get_fisher',
    'get_obs_vec_id',
    'get_obs_cov_mat',
]


def get_param_dict(paramfile):
    """
    Read input params file and store in a dict.

    Parameters:
    paramfile: paramfile to be read.

    Returns:
    param_dict: dictionary with parameter values
    """

    params, paramvals = np.genfromtxt(
        paramfile, delimiter='=', unpack=True, autostrip=True, dtype='unicode'
    )
    param_dict = {}
    for p, pval in zip(params, paramvals):
        if pval in ['T', 'True']:
            pval = True
        elif pval in ['F', 'False']:
            pval = False
        elif pval == 'None':
            pval = None
        else:
            try:
                pval = float(pval)
                if int(pval) == float(pval):
                    pval = int(pval)
            except:
                pass
        # replace unallowed characters in paramname
        p = p.replace('(', '').replace(')', '')
        param_dict[p] = pval
    return param_dict


def get_nl(els, rms_map_T, rms_map_P=None, fwhm=None):
    """
    compute Nl - white noise + beam
    """

    import healpy as H

    if rms_map_P is None:
        rms_map_P = rms_map_T * 1.414

    if fwhm is not None:
        fwhm_radians = np.radians(fwhm / 60.0)
        bl = H.gauss_beam(fwhm_radians, lmax=len(els) - 1)
    else:
        bl = np.arange(len(els))

    rms_map_T_radians = rms_map_T * np.radians(1 / 60.0)
    rms_map_P_radians = rms_map_P * np.radians(1 / 60.0)

    Nl_TT = (rms_map_T_radians) ** 2.0 / bl ** 2.0
    Nl_PP = (rms_map_P_radians) ** 2.0 / bl ** 2.0

    return bl, Nl_TT, Nl_PP


def fix_params(F_mat, param_names, fix_params):

    """
    Fix parameters in a Fisher matrix by removing their rows and columns.

    Fixing a parameter is equivalent to assuming it is known perfectly
    (an infinitely tight prior), so its row and column are dropped before
    the Fisher matrix is inverted.

    Parameters:
    F_mat: 2D array (nparams x nparams) - input Fisher matrix.
    param_names: list - parameter names, in the same order as the rows/columns of F_mat.
    fix_params: list - names of the parameters to fix (remove).
        Names not present in param_names will be ignored.

    Returns:
    F_mat_refined: 2D array (nfree x nfree) - Fisher matrix with the fixed parameters removed.
    param_names_refined: list - names of the remaining (free) parameters, in matrix order.
    """

    # remove parameters that must be fixed
    F_mat_refined = []
    for pcntr1, p1 in enumerate(param_names):
        for pcntr2, p2 in enumerate(param_names):
            if p1 in fix_params or p2 in fix_params:
                continue
            F_mat_refined.append((F_mat[pcntr2, pcntr1]))

    totparamsafterfixing = int(np.sqrt(len(F_mat_refined)))
    F_mat_refined = np.asarray(F_mat_refined).reshape(
        (totparamsafterfixing, totparamsafterfixing)
    )

    param_names_refined = []
    for p in param_names:
        if p in fix_params:
            continue
        param_names_refined.append(p)

    return F_mat_refined, param_names_refined


def add_prior(F_mat, param_names, prior_dic):
    """
    Add Gaussian priors on individual parameters to a Fisher matrix.

    For each parameter p with prior width sigma_p, 1 / sigma_p^2 is added to the
    diagonal element F[p, p]. Priors are assumed to be independent (no correlations
    between parameters are added).

    Parameters:
    F_mat: 2D array (nparams x nparams) - Fisher matrix. Modified in place.
    param_names: list - parameter names, in the same order as the rows/columns of F_mat.
    prior_dic: dict - prior widths, keyed by parameter name: {param_name: sigma}.
        Values are 1-sigma widths (not variances). Parameters not in param_names are ignored.

    Returns:
    F_mat: 2D array (nparams x nparams) - Fisher matrix with the priors added
        (the same array as the input).

    See also:
    get_sigma_of_a_parameter: adds priors (via prior_dic) before extracting parameter errors.
    fix_params: removes parameters entirely (equivalent to an infinitely tight prior).
    """

    if prior_dic is None:
        prior_dic = {}

    for pcntr1, p1 in enumerate(param_names):
        for pcntr2, p2 in enumerate(param_names):
            if p1 == p2 and p1 in prior_dic:
                prior_val = prior_dic[p1]
                F_mat[pcntr2, pcntr1] += 1.0 / prior_val ** 2.0

    return F_mat


def combine_fisher(
    F_mat_arr,
    param_names_arr,
    small_diag_element=1e-3,
    param_names_diff_dic={
        'a_s': 'As',
        'n_s': 'ns',
        'omega_c_h2': 'omch2',
        'omega_b_h2': 'ombh2',
        'w_0': 'ws',
        'w_a': 'wa',
    },
):

    """
    Combine Fisher matrices that may have different parameter sets.

    Parameter names are first converted to a common convention
    (e.g. 'n_s' -> 'ns', 'omega_c_h2' -> 'omch2', 'w_0' -> 'ws'), so the same
    parameter can be matched across matrices. The Fisher matrices are then summed
    over the union of all parameters, which assumes the probes are independent.

    Parameters:
    F_mat_arr: list of 2D arrays - Fisher matrices to combine.
    param_names_arr: list of lists - parameter names for each Fisher matrix, in matrix order.
    small_diag_element: float - small value added to the diagonal of each expanded
        (per-probe) Fisher matrix, so that parameters a probe does not constrain
        don't make it singular. Set to None to skip. Default: 1e-3.
        Not added to the combined matrix.
    param_names_diff_dic: dictionary containing some param mapping.

    Returns:
    combined_F_mat: 2D array (nparams x nparams) - sum of all the Fisher matrices.
    combined_param_names: array - union of all parameter names (sorted alphabetically,
        via np.unique), in combined-matrix order.
    F_mat_mod_arr: list of 2D arrays - each input Fisher matrix expanded to the combined
        parameter set (with small_diag_element on the diagonal), in the same order as
        combined_param_names.
    """

    param_names_arr_mod = []
    for curr_param_names in param_names_arr:
        curr_param_names_mod = []
        for p in curr_param_names:
            if p in param_names_diff_dic:
                curr_param_names_mod.append(param_names_diff_dic[p])
            else:
                curr_param_names_mod.append(p)
        param_names_arr_mod.append(curr_param_names_mod)
    param_names_arr = param_names_arr_mod
    combined_param_names = np.unique(np.concatenate(param_names_arr))
    nparams = len(combined_param_names)

    combined_F_mat = np.zeros((nparams, nparams))
    for curr_param_names, curr_F_mat in zip(param_names_arr, F_mat_arr):
        for pcntr1, p1 in enumerate(curr_param_names):
            for pcntr2, p2 in enumerate(curr_param_names):
                curr_pind1 = np.where(combined_param_names == p1)[0][0]
                curr_pind2 = np.where(combined_param_names == p2)[0][0]
                combined_F_mat[curr_pind2, curr_pind1] += curr_F_mat[pcntr2, pcntr1]

    F_mat_mod_arr = []
    for curr_param_names, curr_F_mat in zip(param_names_arr, F_mat_arr):
        F_mat_mod = np.zeros((nparams, nparams))
        if small_diag_element is not None:
            small_diag_mat = np.zeros_like(F_mat_mod)
            np.fill_diagonal(small_diag_mat, small_diag_element)
            F_mat_mod = F_mat_mod + small_diag_mat

        for pcntr1, p1 in enumerate(curr_param_names):
            for pcntr2, p2 in enumerate(curr_param_names):
                curr_pind1 = np.where(combined_param_names == p1)[0][0]
                curr_pind2 = np.where(combined_param_names == p2)[0][0]
                F_mat_mod[curr_pind2, curr_pind1] += curr_F_mat[pcntr2, pcntr1]
        F_mat_mod_arr.append(F_mat_mod)

    return combined_F_mat, combined_param_names, F_mat_mod_arr


def get_knox_errors_parent(
    els, cl_dic, nl11_dic, fsky, nl22_dic=None, nl12_dic=None, delta_el=None
):
    """
    Get Knox errors for every spectrum in a dictionary of power spectra.

    For each of 'TT', 'EE', 'TE', 'BB', 'PP' found in cl_dic, the matching noise is
    added to the signal and passed to get_knox_errors(). Noise used for each spectrum:
        TT -> nl['TT'];  EE and BB -> nl['EE'];  PP -> nl11['PP'].
        TE -> full Knox error using the TT and EE spectra (signal + noise):
              Delta C_l^TE = sqrt( 1 / ((2l + 1) * fsky * delta_el) )
                             * sqrt( (C_l^TE)^2 + (C_l^TT + N_l^TT) * (C_l^EE + N_l^EE) )
              T and E noise are assumed uncorrelated (N_l^TE = 0). For two maps, the
              temperature of map 1 is paired with the polarisation of map 2.
    For PP with two maps, the second map's noise and the cross-noise are set to zero.
    Any other keys in cl_dic (e.g. 'els', 'Tphi', 'Ephi') are skipped.

    Parameters:
    els: array - multipoles.
    cl_dic: dict - signal power spectra, keyed by spectrum ('TT', 'EE', ...).
        Must contain 'TT' and 'EE' if 'TE' is present.
    nl11_dic: dict - noise power spectra of the first map, keyed by 'TT', 'EE', 'PP'.
    fsky: float - observed sky fraction.
    nl22_dic: dict - noise power spectra of the second map, for cross-spectra.
        Default: None (auto-spectra only).
    nl12_dic: dict - noise cross-spectra of the two maps. Must be given if nl22_dic is.
        Default: None.
    delta_el: float - multipole bin width. Default: None (taken from the spacing of els).

    Returns:
    delta_cl_dic: dict - 1-sigma Knox error at each multipole, with the same spectrum keys.

    See also:
    get_knox_errors: computes the Knox error for a single spectrum.
    get_camb_cl: returns cl_dic in the format expected here.
    get_cmb_fisher: takes delta_cl_dic as input to build the CMB Fisher matrix.
    """

    delta_cl_dic = {}
    for XX in cl_dic:
        if XX not in ['TT', 'EE', 'TE', 'BB', 'PP']:
            continue

        if XX == 'TE':
            assert (
                'TT' in cl_dic and 'EE' in cl_dic
            ), 'TE errors need TT and EE spectra in cl_dic'
            # map 1 temperature x map 2 (or map 1) polarisation
            cl11 = cl_dic['TT'] + nl11_dic['TT']
            if nl22_dic is not None:
                cl22 = cl_dic['EE'] + nl22_dic['EE']
            else:
                cl22 = cl_dic['EE'] + nl11_dic['EE']
            cl12 = cl_dic['TE']  # no TE noise
            delta_cl_dic[XX] = get_knox_errors(
                els, cl11, fsky, cl22=cl22, cl12=cl12, delta_el=delta_el
            )
            continue

        if XX == 'TT':
            noise_key = 'TT'
        elif XX in ['EE', 'BB']:
            noise_key = 'EE'
        elif XX == 'PP':
            noise_key = 'PP'

        cl11 = cl_dic[XX] + nl11_dic[noise_key]
        if nl22_dic is not None:
            if XX == 'PP':  # no second lensing reconstruction: same as before
                nl22 = np.zeros_like(nl11_dic[noise_key])
                nl12 = np.zeros_like(nl11_dic[noise_key])
            else:
                nl22 = nl22_dic[noise_key]
                nl12 = nl12_dic[noise_key]
            cl22 = cl_dic[XX] + nl22
            cl12 = cl_dic[XX] + nl12
        else:
            cl22, cl12 = None, None

        delta_cl_dic[XX] = get_knox_errors(
            els, cl11, fsky, cl22=cl22, cl12=cl12, delta_el=delta_el
        )

    return delta_cl_dic


def get_knox_errors(els, cl11, fsky, cl22=None, cl12=None, delta_el=None):

    """
    Get Knox (Gaussian) errors on binned power spectra.

    For an auto-spectrum:
        Delta C_l = sqrt( 2 / ((2l + 1) * fsky * delta_el) ) * C_l^{tot}
    For a cross-spectrum of maps 1 and 2:
        Delta C_l = sqrt( 1 / ((2l + 1) * fsky * delta_el) ) * sqrt( (C_l^{12})^2 + C_l^{11} C_l^{22} )

    Parameters:
    els: array - multipoles (bin centres).
    cl11: array - signal + noise power spectrum of the first map.
    fsky: float - observed sky fraction.
    cl22: array - signal + noise power spectrum of the second map.
        Only needed for cross-spectra. Default: None (auto-spectrum).
    cl12: array - signal + noise cross-spectrum of the two maps.
        Only needed for cross-spectra. Default: None (auto-spectrum).
    delta_el: float - multipole bin width.
        Default: None, which uses the spacing of the first two elements of els.

    Returns:
    cl_knox_err: array - 1-sigma error on C_l at each multipole, in the same units as the input spectra.
        Any NaN or inf values are set to 0.
    """

    if delta_el is None:
        delta_el = np.diff(els)[0]

    if cl22 is not None and cl12 is not None:
        cl_total = np.sqrt((cl12 ** 2.0 + cl11 * cl22) / 2.0)
    else:
        cl_total = cl11

    cl_knox_err = np.sqrt(2.0 / (2.0 * els + 1.0) / fsky / delta_el) * (cl_total)
    cl_knox_err[np.isnan(cl_knox_err)] = 0.0
    cl_knox_err[np.isinf(cl_knox_err)] = 0.0

    return cl_knox_err


def get_sigma_of_a_parameter(
    F_mat, param_names, desired_param_arr, prior_dic=None, fix_params_arr=None
):
    """
    Get the marginalised 1-sigma errors on parameters from a Fisher matrix.

    Optionally adds Gaussian priors and fixes parameters first, then inverts the Fisher
    matrix to get the parameter covariance. The error on parameter p is
        sigma(p) = sqrt( (F^{-1})_{pp} ),
    i.e. marginalised over all other (free) parameters.

    Parameters:
    F_mat: 2D array (nparams x nparams) - Fisher matrix. Not modified (a copy is used).
    param_names: list - parameter names, in the same order as the rows/columns of F_mat.
    desired_param_arr: list - parameters for which to return sigma. Each must be in
        param_names and not in fix_params_arr.
    prior_dic: dict - Gaussian prior widths, keyed by parameter name: {param_name: sigma}.
        Default: None (no priors).
    fix_params_arr: list - parameters to fix (remove) before inverting. Default: None.

    Returns:
    sigma_vals: dict - marginalised 1-sigma error for each parameter in desired_param_arr.
        If F_mat is all zeros, every sigma is set to 0.

    See also:
    add_prior: adds the Gaussian priors.
    fix_params: removes the fixed parameters.
    combine_fisher: combines Fisher matrices before calling this.
    """

    F_mat_mod = np.copy(F_mat)
    if not np.any(F_mat_mod):
        sigma_vals = {}
        if desired_param_arr is not None:
            for desired_param in desired_param_arr:
                sigma_vals[desired_param] = 0.0
        return sigma_vals

    param_names_mod = np.copy(param_names)

    param_names_mod = np.asarray(param_names_mod)

    if prior_dic is not None:  # add priors.
        F_mat_mod = add_prior(F_mat_mod, param_names_mod, prior_dic)

    if fix_params_arr is not None:
        F_mat_mod, param_names_mod = fix_params(
            F_mat_mod, param_names_mod, np.asarray(fix_params_arr)
        )

    cov_mat = np.linalg.inv(F_mat_mod)
    param_names_mod = np.asarray(param_names_mod)

    sigma_vals = {}
    if desired_param_arr is not None:
        for desired_param in desired_param_arr:
            if desired_param not in param_names_mod:
                print('\t%s not in the Fisher matrix / params' % (desired_param))
                continue
            # print('\textract sigma(%s)' %(desired_param))
            pind = np.where(param_names_mod == desired_param)
            pcntr1, pcntr2 = pind, pind
            cov_inds_to_extract = [
                (pcntr1, pcntr1),
                (pcntr1, pcntr2),
                (pcntr2, pcntr1),
                (pcntr2, pcntr2),
            ]
            cov_extract = np.asarray(
                [cov_mat[ii] for ii in cov_inds_to_extract]
            ).reshape((2, 2))
            sigma = cov_extract[0, 0] ** 0.5

            sigma_vals[desired_param] = sigma

    return sigma_vals


def set_cosmo(param_dict, baselinecosmo='Flatw0waCDM', use_hsq_units=True):
    """
    Set up an astropy cosmology object from a parameter dictionary.

    Parameters:
    param_dict: dict containing the parameter values;
        Required keys: 'h' (or 'H0'), 'ombh2', 'tcmb', 'mnu', 'neff';
        Use 'omch2' if use_hsq_units is True, otherwise use 'omega_m';
        Use 'ws' for FlatwCDM;
        and Use 'ws' and 'wa' for Flatw0waCDM.
        Note: if 'H0' is present, param_dict['h'] = H0/100 is set in place.
    baselinecosmo: str - baseline cosmology: 'FlatLambdaCDM', 'FlatwCDM' or 'Flatw0waCDM'.
        Default: 'Flatw0waCDM'. FlatwCDM is built as Flatw0waCDM with wa fixed at 0.
    use_hsq_units: bool - if True, the matter density is taken from 'omch2' (physical
        density, Om0 = (omch2+ombh2) / h^2). If False, it is taken directly from 'omega_m'.
        Default: True.

    Returns:
    cosmo: astropy.cosmology object - flat cosmology with one massive neutrino of mass 'mnu' (eV).
    """
    """
    Set input cosmology.

    Parameters:
    param_dict: dictionary with parameter values
    baselinecosmo: Baseline cosmology to use.
        Default is Flatw0waCDM

    Returns:
    cosmo: cosmology that was set.
    """
    assert baselinecosmo in ['FlatLambdaCDM', 'FlatwCDM', 'Flatw0waCDM']
    if 'H0' in param_dict:
        param_dict['h'] = param_dict['H0'] / 100.0
    if baselinecosmo == 'FlatLambdaCDM':
        if use_hsq_units:
            cosmo = astropy.cosmology.FlatLambdaCDM(
                H0=param_dict['h'] * 100.0,
                Om0=(param_dict['omch2'] + param_dict['ombh2'])
                / param_dict['h'] ** 2.0,
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
            )

        else:
            cosmo = astropy.cosmology.FlatLambdaCDM(
                H0=param_dict['h'] * 100.0,
                Om0=param_dict['omega_m'],
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
            )
    elif baselinecosmo == 'FlatwCDM':
        if use_hsq_units:
            cosmo = astropy.cosmology.Flatw0waCDM(
                H0=param_dict['h'] * 100.0,
                Om0=(param_dict['omch2'] + param_dict['ombh2'])
                / param_dict['h'] ** 2.0,
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
                w0=param_dict['ws'],
            )
        else:
            cosmo = astropy.cosmology.Flatw0waCDM(
                H0=param_dict['h'] * 100.0,
                Om0=param_dict['omega_m'],
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
                w0=param_dict['ws'],
            )
    elif baselinecosmo == 'Flatw0waCDM':
        if use_hsq_units:
            cosmo = astropy.cosmology.Flatw0waCDM(
                H0=param_dict['h'] * 100.0,
                Om0=(param_dict['omch2'] + param_dict['ombh2'])
                / param_dict['h'] ** 2.0,
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
                w0=param_dict['ws'],
                wa=param_dict['wa'],
            )
        else:
            cosmo = astropy.cosmology.Flatw0waCDM(
                H0=param_dict['h'] * 100.0,
                Om0=param_dict['omega_m'],
                Ob0=param_dict['ombh2'] / param_dict['h'] ** 2.0,
                Tcmb0=param_dict['tcmb'],
                m_nu=[0.0, 0.0, param_dict['mnu']] * u.eV,
                Neff=param_dict['neff'],
                w0=param_dict['ws'],
                wa=param_dict['wa'],
            )
    return cosmo


def get_distance_modulus(
    zarr,
    param_dict,
    baselinecosmo='Flatw0waCDM',
    use_hsq_units=True,
    camb_or_astropy='camb',
):

    """
    Get the distance modulus at a set of redshifts, using either CAMB or astropy.

    The distance modulus is
        mu(z) = 5 * log10( D_L(z) / 10 pc ),  with  D_L(z) = (1 + z)^2 * D_A(z).

    Parameters:
    zarr: array - redshifts at which to compute the distance modulus.
        Must be a numpy array (not a list) for camb_or_astropy = 'camb'.
    param_dict: dict - parameter values.
        For 'camb': all keys needed by set_camb() (e.g. 'h', 'ombh2', 'omch2', 'ws', 'wa',
        'mnu', 'neff', 'omk', 'tau', 'As', 'ns', 'r', 'nrun', 'YHe', 'Alens', 'num_nu_massive').
        For 'astropy': the keys needed by set_cosmo().
    baselinecosmo: str - baseline cosmology for astropy: 'FlatLambdaCDM', 'FlatwCDM' or
        'Flatw0waCDM'. Only used if camb_or_astropy = 'astropy'. Default: 'Flatw0waCDM'.
    use_hsq_units: bool - passed to set_cosmo(): take the matter density from physical
        densities (True) or from 'omega_m' (False). Only used if camb_or_astropy = 'astropy'.
        Default: True.
    camb_or_astropy: str - 'camb' to use CAMB's angular diameter distance (dark energy via
        the PPF w0-wa model; curvature from 'omk'), or 'astropy' to use cosmo.distmod
        (always flat). Default: 'camb'.
        Must be either ['camb', 'astropy']

    Returns:
    distance_modulus_arr: array - distance modulus (mag) at each redshift in zarr.

    See also:
    set_camb: sets up the CAMB cosmology used for camb_or_astropy = 'camb'.
    set_cosmo: sets up the astropy cosmology used for camb_or_astropy = 'astropy'.
    get_distance_modulus_derivatives: derivatives of the distance modulus w.r.t. parameters.
    """

    assert camb_or_astropy in ['camb', 'astropy']

    if camb_or_astropy == 'camb':
        pars, results = set_camb(param_dict, lmax=10, WantTransfer=False)
        angular_diameter_distance = np.asarray(
            [results.angular_diameter_distance(z) for z in zarr]
        )
        distance_modulus_arr = 5 * np.log10(
            (1 + zarr) * (1 + zarr) * angular_diameter_distance * 1e6 / 10.0
        )
    elif camb_or_astropy == 'astropy':
        cosmo = set_cosmo(
            param_dict, baselinecosmo=baselinecosmo, use_hsq_units=use_hsq_units
        )
        distance_modulus_arr = np.asarray([cosmo.distmod(z).value for z in zarr])

    return distance_modulus_arr


def get_distance_modulus_derivatives(
    zarr,
    param_dict,
    params,
    stretch_x1arr=None,
    color_carr=None,
    stepsize_frac=0.01,
    baselinecosmo='Flatw0waCDM',
    use_hsq_units=True,
):
    r"""
    obtain derivatives of distance modules (DM) w.r.t cosmological and SNe parameters

    Latex str:
    Eq. (1) in page 6 bottom of https://arxiv.org/abs/2401.02929
    $\mu_{{\rm obs}, i} = m_{x, i} + \alpha x_{1, i} - \beta c_{i} + \gamma G_{{\rm host}, i} - M - \Delta \mu_{{\rm bias}, i}$

    zarr: float array - redshift for which DM derivatives are required
    param_dict: dictionary with parameter values
    params: params to calcualte the derivatives for
    stretch_x1arr: SNe stretch x1. Necessary for alpha.
    color_carr: SNe colour c. Necessary for beta.
    stepsize_frac: stepsize to be used for parameters for the finite difference method.
        Default: 10 per cent of the fiducial parameter value (stepsize_frac * fiducial_parameter_value)
    baselinecosmo: Baseline cosmology to use.
        Default is Flatw0waCDM
    camb_or_astropy: str - 'camb' to use CAMB's angular diameter distance (dark energy via
        the PPF w0-wa model; curvature from 'omk'), or 'astropy' to use cosmo.distmod
        (always flat). Default: 'camb'.
        Must be either ['camb', 'astropy']

    Returns:
    distance_modulus_deriv_dict: distance_modulus derivative dictionary. Keys are the redshift values.
    """

    cosmo_params = ['omch2', 'ws', 'wa', 'omega_m']
    global_additive_bias_params = ['M', 'b']
    sne_additive_bias_params = ['alpha', 'beta']

    if 'alpha' in params:
        assert stretch_x1arr is not None
    if 'beta' in params:
        assert color_carr is not None

    distance_modulus_deriv_dict = {}
    for zcntr, z in enumerate(zarr):
        ###print(z, end = '  ')
        # print('Redshift = %g' %(z))
        distance_modulus_deriv_dict[zcntr] = {}
        for ppp in params:
            pval = param_dict[ppp]
            ##print(ppp, pval)
            if pval == 0:
                pval_step = stepsize_frac
            else:
                pval_step = pval * stepsize_frac

            if ppp in cosmo_params:

                # run twice for finite difference method
                param_dict_mod = copy.deepcopy(param_dict)
                distance_modulus_arr = []
                for diter in range(2):
                    if diter == 0:  # pval - step
                        param_dict_mod[ppp] = pval - pval_step
                    elif diter == 1:  # pval + step
                        param_dict_mod[ppp] = pval + pval_step

                    # set cosmo
                    cosmo = set_cosmo(
                        param_dict_mod,
                        baselinecosmo=baselinecosmo,
                        use_hsq_units=use_hsq_units,
                    )

                    # get distance modules
                    curr_dist_mod = cosmo.distmod(z).value
                    ##print(ppp, param_dict_mod[ppp], curr_dist_mod)

                    distance_modulus_arr.append(curr_dist_mod)

                # get derivative
                deriv_val = (distance_modulus_arr[1] - distance_modulus_arr[0]) / (
                    2 * pval_step
                )
            elif ppp in global_additive_bias_params:
                deriv_val = 1.0
            elif ppp in sne_additive_bias_params:
                if ppp == 'alpha':
                    deriv_val = stretch_x1arr[zcntr]
                elif ppp == 'beta':  # equation is negative beta
                    deriv_val = -color_carr[zcntr]

            distance_modulus_deriv_dict[zcntr][ppp] = deriv_val

            ##sys.exit()

    return distance_modulus_deriv_dict


def set_camb(
    param_dict,
    thetastar_or_cosmomctheta_or_h='h',
    lmax=None,
    WantTransfer=True,
    z_arr_for_matter_power=None,
):

    """
    Set up a CAMB cosmology from a parameter dictionary and run CAMB.

    Dark energy uses the PPF w0-wa model (w = 'ws', wa = 'wa'). If the 'As' value is
    greater than 3, it is interpreted as ln(1e10 As) and converted to As.

    Parameters:
    param_dict: dict - parameter values. Always required: 'ombh2', 'omch2', 'neff', 'mnu',
        'omk', 'tau', 'YHe', 'Alens', 'num_nu_massive', 'ws', 'wa', 'As', 'ns', 'r', 'nrun',
        plus the parameter chosen by thetastar_or_cosmomctheta_or_h ('h', 'thetastar' or
        'cosmomc_theta').
        If lmax is None, also: 'max_l_tensor', 'max_eta_k_tensor', 'AccuracyBoost',
        'lAccuracyBoost', 'lSampleBoost', 'do_late_rad_truncation', 'max_l_limit',
        'lens_potential_accuracy', 'max_eta_k'.
    thetastar_or_cosmomctheta_or_h: str - parameter used to fix the expansion rate:
        'h' (H0 = 100 h), 'thetastar' (angular size of the sound horizon) or
        'cosmomc_theta' (CosmoMC approximation to it). Default: 'h'.
    lmax: int - if None, use the full accuracy and lmax settings from param_dict
        (for CMB power spectra). If given, use CAMB defaults with set_for_lmax(lmax);
        a small value (e.g. 10) gives a fast setup for background quantities such as distances.
        Default: None.
    WantTransfer: bool - compute matter transfer functions. Default: True.
    z_arr_for_matter_power: array - redshifts at which to compute the matter power spectrum
        (kmax = 2), e.g. to get sigma8. Default: None (not computed).

    Returns:
    pars: camb.CAMBparams - the CAMB parameter object.
    results: camb.CAMBdata - CAMB results (distances, power spectra, sigma8, etc.).

    See also:
    get_camb_cl: CMB power spectra (via cobaya, or CAMB directly).
    get_distance_modulus: uses set_camb() for CAMB-based distance moduli.
    get_cosmo_param_derivatives: uses set_camb() for derived-parameter derivatives.
    """

    import camb, copy
    from camb.dark_energy import DarkEnergyPPF, DarkEnergyFluid

    assert thetastar_or_cosmomctheta_or_h in ['thetastar', 'cosmomc_theta', 'h']

    if lmax is None:
        pars = camb.CAMBparams(
            max_l_tensor=param_dict['max_l_tensor'],
            max_eta_k_tensor=param_dict['max_eta_k_tensor'],
            WantTransfer=WantTransfer,
        )
        # setting accuracy/lmax seprately
        pars.set_accuracy(
            AccuracyBoost=param_dict['AccuracyBoost'],
            lAccuracyBoost=param_dict['lAccuracyBoost'],
            lSampleBoost=param_dict['lSampleBoost'],
            DoLateRadTruncation=param_dict['do_late_rad_truncation'],
        )
        ###pars.set_for_lmax(int(param_dict['max_l_limit']), lens_potential_accuracy=param_dict['lens_potential_accuracy'])
    else:
        pars = camb.CAMBparams(WantTransfer=WantTransfer)
        pars.set_for_lmax(int(lmax))

    if 'r' in param_dict:
        if param_dict['r'] > 0:
            pars.WantTensors = True
    else:
        pars.WantTensors = False

    # pars.set_dark_energy(param_dict['ws'])#, wa=param_dict['wa'])
    pars.DarkEnergy = DarkEnergyPPF(w=param_dict['ws'], wa=param_dict['wa'])
    ###pars.InitPower.set_params(ns=param_dict['ns'], r=param_dict['r'], As = param_dict['As'])
    if thetastar_or_cosmomctheta_or_h == 'thetastar':
        pars.set_cosmology(
            thetastar=param_dict['thetastar'],
            ombh2=param_dict['ombh2'],
            omch2=param_dict['omch2'],
            nnu=param_dict['neff'],
            mnu=param_dict['mnu'],
            omk=param_dict['omk'],
            tau=param_dict['tau'],
            YHe=param_dict['YHe'],
            Alens=param_dict['Alens'],
            num_massive_neutrinos=param_dict['num_nu_massive'],
        )
        # pars.set_cosmology(cosmomc_theta=param_dict['thetastar'], ombh2=param_dict['ombh2'], omch2=param_dict['omch2'], nnu = param_dict['neff'], mnu=param_dict['mnu'], omk=param_dict['omk'], tau=param_dict['tau'], YHe = param_dict['YHe'], Alens = param_dict['Alens'], num_massive_neutrinos = param_dict['num_nu_massive'])
    elif thetastar_or_cosmomctheta_or_h == 'cosmomc_theta':
        pars.set_cosmology(
            cosmomc_theta=param_dict['cosmomc_theta'],
            ombh2=param_dict['ombh2'],
            omch2=param_dict['omch2'],
            nnu=param_dict['neff'],
            mnu=param_dict['mnu'],
            omk=param_dict['omk'],
            tau=param_dict['tau'],
            YHe=param_dict['YHe'],
            Alens=param_dict['Alens'],
            num_massive_neutrinos=param_dict['num_nu_massive'],
        )
        # pars.set_cosmology(cosmomc_theta=param_dict['thetastar'], ombh2=param_dict['ombh2'], omch2=param_dict['omch2'], nnu = param_dict['neff'], mnu=param_dict['mnu'], omk=param_dict['omk'], tau=param_dict['tau'], YHe = param_dict['YHe'], Alens = param_dict['Alens'], num_massive_neutrinos = param_dict['num_nu_massive'])
    elif thetastar_or_cosmomctheta_or_h == 'h':
        pars.set_cosmology(
            H0=param_dict['h'] * 100.0,
            ombh2=param_dict['ombh2'],
            omch2=param_dict['omch2'],
            nnu=param_dict['neff'],
            mnu=param_dict['mnu'],
            omk=param_dict['omk'],
            tau=param_dict['tau'],
            YHe=param_dict['YHe'],
            Alens=param_dict['Alens'],
            num_massive_neutrinos=param_dict['num_nu_massive'],
        )

    if z_arr_for_matter_power is not None:
        pars.set_matter_power(redshifts=z_arr_for_matter_power, kmax=2.0)  # get sigma8

    # https://camb.readthedocs.io/en/latest/camb.html
    if lmax is None:
        pars.set_for_lmax(
            int(param_dict['max_l_limit']),
            lens_potential_accuracy=param_dict['lens_potential_accuracy'],
            max_eta_k=param_dict['max_eta_k'],
        )

    if 'logA' in param_dict:
        if 'As' not in param_dict:
            param_dict['As'] = np.exp(param_dict['logA']) / 1e10

    pars.InitPower.set_params(
        ns=param_dict['ns'],
        r=param_dict['r'],
        As=param_dict['As'],
        nrun=param_dict['nrun'],
    )

    return pars


def get_camb_cl(
    param_dict,
    which_spectra,
    raw_cl=True,
    thetastar_or_cosmomctheta_or_h='h',
    delta_l=1,
    required_spectra=['TT', 'EE', 'TE', 'BB', 'PP', 'Tphi', 'Ephi'],
    return_dl=False,
    lmin_dic=None,
    lmax_dic=None,
    WantTransfer=False,
    z_arr_for_matter_power=None,
    use_cobaya_based_setup=False,
    quiet=True,
):

    """
    set CAMB cosmology and get power spectra in uK^2 units
    """

    if not quiet:
        print('set CAMB cosmology and get power spectra in uK^2 units')

    if use_cobaya_based_setup:
        params_for_camb = ['ombh2', 'omch2', 'H0', 'tau', 'As', 'ns', 'mnu', 'nnu']
        if 'H0' not in param_dict:
            param_dict['H0'] = param_dict['h'] * 100.0
        fiducial_params = {}
        for ppp in params_for_camb:
            if ppp == 'nnu':
                fiducial_params[ppp] = param_dict['neff']
            else:
                fiducial_params[ppp] = param_dict[ppp]

        if 'halofit_version' not in param_dict:
            param_dict['halofit_version'] = 'mead2020'
        if 'HMCode_logT_AGN' not in param_dict:
            param_dict['HMCode_logT_AGN'] = 7.8
        if 'neutrino_hierarchy' not in param_dict:
            param_dict['neutrino_hierarchy'] = 'degenerate'
        if 'nonlinear' not in param_dict:
            param_dict['nonlinear'] = None

        info_fiducial = {
            "params": fiducial_params,
            "likelihood": {"one": None},
            # "theory": {"camb": {"extra_args": {"num_massive_neutrinos": 1}}},
            "theory": {
                "camb": {
                    "extra_args": {
                        "num_massive_neutrinos": param_dict['num_nu_massive'],
                        "halofit_version": param_dict['halofit_version'],
                        "HMCode_logT_AGN": param_dict['HMCode_logT_AGN'],
                        "neutrino_hierarchy": param_dict['neutrino_hierarchy'],
                        "nonlinear": param_dict['nonlinear'],
                    }
                }
            },
            ###"packages_path": packages_path,
        }

        from cobaya.model import get_model

        model_fiducial = get_model(info_fiducial)

        # Declare our desired theory product
        # (there is no cosmological likelihood doing it for us)
        l_max = int(param_dict['max_l_limit'])
        if which_spectra == 'lensed_scalar':
            model_fiducial.add_requirements(
                {
                    "Cl": {
                        "tt": l_max,
                        "ee": l_max,
                        "te": l_max,
                        "pp": l_max,
                        "bb": l_max,
                        "tphi": l_max,
                        "ephi": l_max,
                    }
                }
            )
        elif which_spectra == 'unlensed_scalar':
            model_fiducial.add_requirements(
                {"Cl": {"tt": l_max, "ee": l_max, "te": l_max, "bb": l_max}}
            )

        # Compute and extract the CMB power spectrum
        # (In muK^-2, without l(l+1)/(2pi) factor)
        # notice the empty dictionary below: all parameters are fixed
        model_fiducial.logposterior({})
        if which_spectra == 'lensed_scalar':
            cl_cmb_specs = model_fiducial.provider.get_Cl(
                ell_factor=False, units="muK2"
            )
        elif which_spectra == 'unlensed_scalar':
            cl_cmb_specs = model_fiducial.provider.unlensed_Cl(
                ell_factor=False, units="muK2"
            )

        cl_tt = cl_cmb_specs.get("tt")
        cl_ee = cl_cmb_specs.get("ee")
        cl_te = cl_cmb_specs.get("te")
        cl_bb = cl_cmb_specs.get("bb")
        if which_spectra == 'lensed_scalar':
            cl_phiphi = cl_cmb_specs.get("pp")
            cl_tphi = cl_cmb_specs.get("tphi")
            cl_ephi = cl_cmb_specs.get("ephi")
        elif which_spectra == 'unlensed_scalar':
            cl_phiphi = np.zeros(len(cl_tt))
            cl_tphi = np.zeros(len(cl_tt))
            cl_ephi = np.zeros(len(cl_tt))
        els = np.arange(len(cl_tt))
        pars = None
    else:

        import camb

        param_dict['lmax'] = param_dict['max_l_limit']
        pars = set_camb(
            param_dict,
            thetastar_or_cosmomctheta_or_h=thetastar_or_cosmomctheta_or_h,
            lmax=param_dict['max_l_limit'],
            WantTransfer=WantTransfer,
            z_arr_for_matter_power=z_arr_for_matter_power,
        )

        els = np.arange(param_dict['min_l_limit'], param_dict['max_l_limit'] + 1)

        results = camb.get_results(pars)

        # get dictionary of CAMb power spectra
        powers = results.get_cmb_power_spectra(
            pars, lmax=param_dict['max_l_limit'], raw_cl=raw_cl
        )  # , spectra = [which_spectra])#, CMb_unit=None, raw_cl=False)

        # get only the required ell range since powerspectra start from ell=0 by default
        for keyname in powers:
            powers[keyname] = powers[keyname][param_dict['min_l_limit'] :, :]

        if (
            not raw_cl
        ):  # 20200529: also valid for lensing (see https://camb.readthedocs.io/en/latest/_modules/camb/results.html#CAMbdata.get_lens_potential_cls)
            powers[which_spectra] = (
                powers[which_spectra] * 2 * np.pi / (els[:, None] * (els[:, None] + 1))
            )

        # tcmb factor
        if pars.OutputNormalization == 1:
            powers[which_spectra] = param_dict['tcmb'] ** 2.0 * powers[which_spectra]

        # uK
        powers[which_spectra] *= 1e12
        cl_tt, cl_ee, cl_bb, cl_te = powers[which_spectra].T

        # lensing
        cl_phiphi, cl_tphi, cl_ephi = powers['lens_potential'].T

    cl_dic = {}
    cl_dic['els'] = els
    if 'TT' in required_spectra:
        cl_dic['TT'] = cl_tt
    if 'EE' in required_spectra:
        cl_dic['EE'] = cl_ee
    if 'BB' in required_spectra:
        cl_dic['BB'] = cl_bb
    if 'TE' in required_spectra:
        cl_dic['TE'] = cl_te
    if 'PP' in required_spectra:
        cl_dic['PP'] = cl_phiphi
    if 'Tphi' in required_spectra:
        cl_dic['Tphi'] = cl_tphi
    if 'Ephi' in required_spectra:
        cl_dic['Ephi'] = cl_ephi

    return pars, cl_dic


def get_camb_cl_and_derivatives(
    params,
    param_dict,
    param_steps_dict=None,
    stepsize_frac=0.01,
    raw_cl=True,
    which_spectra='lensed_scalar',
    delta_l=1.0,
    thetastar_or_cosmomctheta_or_h='h',
    get_derivatives=True,
    required_spectra=['TT', 'EE', 'TE', 'BB', 'PP', 'Tphi', 'Ephi'],
    return_dl=False,
    use_cobaya_based_setup=False,
    quiet=True,
):

    """
    Get CMB power spectra from CAMB, and optionally their derivatives with respect to parameters.

    The fiducial spectra are computed with get_camb_cl(). For each parameter p, the
    derivative is a central finite difference:
        dC_l/dp = [ C_l(p + step) - C_l(p - step) ] / (2 * step),
    with all other parameters held at their fiducial values.

    Parameters:
    params: list - parameter names to take derivatives with respect to. Each must be a key
        of param_dict. Processed in alphabetical order.
    param_dict: dict - fiducial parameter values, plus the CAMB settings needed by
        get_camb_cl() / set_camb() (e.g. 'min_l_limit', 'max_l_limit', 'tcmb').
        Not modified (a copy is used).
    param_steps_dict: dict - absolute step size for each parameter in params, keyed by name.
        Default: None, which uses stepsize_frac.
    stepsize_frac: float - step size as a fraction of the fiducial value
        (step = stepsize_frac * fiducial value). If the fiducial value is 0, stepsize_frac
        itself is used as the absolute step. Only used if param_steps_dict is None.
        Default: 0.01 (1 per cent).
    raw_cl: bool - if True, return C_l; if False, return D_l = l(l+1) C_l / (2 pi).
        Default: True.
    which_spectra: str - CAMB spectra to return: 'lensed_scalar' or 'unlensed_scalar'
        (with use_cobaya_based_setup = False, any key of CAMB's get_cmb_power_spectra(),
        e.g. 'total'). Default: 'lensed_scalar'.
    delta_l: float - passed to get_camb_cl() but not used. Default: 1.
    thetastar_or_cosmomctheta_or_h: str - parameter used to fix the expansion rate:
        'h', 'thetastar' or 'cosmomc_theta'. Passed to set_camb(). Default: 'h'.
    get_derivatives: bool - if False, only the fiducial spectra are computed. Default: True.
    required_spectra: list - spectra to return: any of 'TT', 'EE', 'TE', 'BB', 'PP',
        'Tphi', 'Ephi'. Default: all of them.
    return_dl: bool - passed to get_camb_cl() but not used (see raw_cl). Default: False.
    use_cobaya_based_setup: bool - if True, compute the spectra through cobaya's CAMB
        interface; if False, call CAMB directly. Default: False.
    quiet: bool - if False, print progress. Default: True.

    Returns:
    pars: camb.CAMBparams - CAMB parameters for the fiducial cosmology
        (None if use_cobaya_based_setup is True).
    cl_dic: dict - fiducial spectra in uK^2, keyed by 'els' and the names in required_spectra.
    cl_deriv_dic: dict - derivatives, keyed by parameter and then by spectrum:
        cl_deriv_dic[param][spectrum] is an array with the same length as cl_dic['els'].
        None if get_derivatives is False.

    Notes:
    When stepping 'h', any 'H0' in the parameter dictionary is removed so that it is
    recomputed from the stepped 'h'. Likewise, when stepping 'logA', any 'As' is removed
    so that it is recomputed from the stepped 'logA'.

    See also:
    get_camb_cl: computes the spectra at a single set of parameter values.
    set_camb: sets up the CAMB cosmology.
    get_knox_errors_parent: errors on the spectra in cl_dic.
    get_obs_cov_mat, get_fisher: use cl_dic and cl_deriv_dic to build the Fisher matrix.
    """

    import copy

    # derived parameters that must be recomputed when their parent parameter is stepped
    derived_param_dic = {'h': 'H0', 'logA': 'As'}

    # clean copy of the fiducial parameters, before get_camb_cl() adds keys to it in place
    param_dict_fid = copy.deepcopy(param_dict)

    # Fiducial Cl
    if not quiet:
        print('\nGet fiducial CAMB power spectra. Spectra = %s' % (which_spectra))
    pars, cl_dic = get_camb_cl(
        copy.deepcopy(param_dict_fid),
        which_spectra,
        thetastar_or_cosmomctheta_or_h=thetastar_or_cosmomctheta_or_h,
        delta_l=delta_l,
        required_spectra=required_spectra,
        raw_cl=raw_cl,
        return_dl=return_dl,
        use_cobaya_based_setup=use_cobaya_based_setup,
        quiet=quiet,
    )

    cl_deriv_dic = None
    if get_derivatives:  # derivatives
        if not quiet:
            print(
                '\nGet derivatives of CAMB power spectra. Spectra = %s'
                % (which_spectra)
            )
        cl_deriv_dic = {}
        for ppp in sorted(params):

            if not quiet:
                print('\tparam for derivative = %s' % (ppp))

            # step size
            pval = param_dict_fid[ppp]
            if param_steps_dict is not None:
                pval_step = param_steps_dict[ppp]
            else:
                if pval == 0:  # if the param's fiducial value is zero
                    pval_step = stepsize_frac
                else:
                    pval_step = pval * stepsize_frac
            pval_low = pval - pval_step
            pval_high = pval + pval_step

            # modify param values
            param_dict_low = copy.deepcopy(param_dict_fid)
            param_dict_high = copy.deepcopy(param_dict_fid)
            param_dict_low[ppp] = pval_low
            param_dict_high[ppp] = pval_high

            # remove derived parameters so they are recomputed from the stepped parameter
            if ppp in derived_param_dic:
                param_dict_low.pop(derived_param_dic[ppp], None)
                param_dict_high.pop(derived_param_dic[ppp], None)

            if not quiet:
                print(
                    '\t\tvalues: fid=%g, low=%g, high=%g, step=%g'
                    % (pval, pval_low, pval_high, pval_step)
                )

            dummypars, cl_mod_dic_low = get_camb_cl(
                param_dict_low,
                which_spectra,
                thetastar_or_cosmomctheta_or_h=thetastar_or_cosmomctheta_or_h,
                delta_l=delta_l,
                required_spectra=required_spectra,
                raw_cl=raw_cl,
                return_dl=return_dl,
                use_cobaya_based_setup=use_cobaya_based_setup,
                quiet=quiet,
            )
            dummypars, cl_mod_dic_high = get_camb_cl(
                param_dict_high,
                which_spectra,
                thetastar_or_cosmomctheta_or_h=thetastar_or_cosmomctheta_or_h,
                delta_l=delta_l,
                required_spectra=required_spectra,
                raw_cl=raw_cl,
                return_dl=return_dl,
                use_cobaya_based_setup=use_cobaya_based_setup,
                quiet=quiet,
            )

            cl_deriv_dic[ppp] = {}
            for XX in cl_dic:  # loop over TT, EE, BB, TE, and lensing
                if XX == 'els':
                    continue
                cl_deriv_dic[ppp][XX] = (cl_mod_dic_high[XX] - cl_mod_dic_low[XX]) / (
                    2 * pval_step
                )

    return pars, cl_dic, cl_deriv_dic


def get_sne_distance_modulus_fisher(
    params, covariance, zarr, distance_modulus_deriv_dict, cov_inv=None
):

    """
    Get the Fisher matrix for a set of supernova distance moduli.

    For N supernovae with distance-modulus covariance C, the Fisher matrix is
        F_ij = (d mu / d p_i)^T  C^{-1}  (d mu / d p_j),
    where d mu / d p_i is the length-N vector of derivatives of the distance modulus
    with respect to parameter p_i, evaluated at each supernova's redshift.

    Parameters:
    params: list - parameter names. Sets the order of the rows/columns of F.
    covariance: 2D array (N x N) - covariance of the distance moduli (statistical +
        systematic). Not used if cov_inv is given.
    zarr: array - redshifts of the N supernovae, in the same order as the covariance.
    distance_modulus_deriv_dict: dict - derivatives of the distance modulus, keyed by
        redshift and then by parameter name: distance_modulus_deriv_dict[z][p].
        Output of get_distance_modulus_derivatives().
    cov_inv: 2D array (N x N) - precomputed inverse covariance. Default: None, in which
        case it is computed with scipy.linalg.pinv(covariance). Pass it in to avoid
        recomputing it when calling this function several times.

    Returns:
    F: 2D array (nparams x nparams) - symmetric Fisher matrix, in the order of params.

    See also:
    get_distance_modulus_derivatives: computes distance_modulus_deriv_dict.
    combine_fisher: combines this with other Fisher matrices (e.g. CMB).
    """

    npar = len(params)
    F = np.zeros([npar, npar])

    if cov_inv is None:
        cov_inv = sc.linalg.pinv(covariance)

    param_combinations = []
    for pcnt, p in enumerate(params):
        for pcnt2, p2 in enumerate(params):
            param_combinations.append([p, p2, pcnt, pcnt2])

    for (p1, p2, pcnt1, pcnt2) in param_combinations:

        if pcnt2 < pcnt1:
            continue

        der1 = np.asarray(
            [distance_modulus_deriv_dict[zcntr][p1] for zcntr, z in enumerate(zarr)]
        )
        der2 = np.asarray(
            [distance_modulus_deriv_dict[zcntr][p2] for zcntr, z in enumerate(zarr)]
        )

        curr_val = der1 @ (cov_inv @ der2)

        F[pcnt2, pcnt1] += curr_val
        if pcnt1 != pcnt2:
            F[pcnt1, pcnt2] += curr_val

    return F


def get_fisher(ell, params, deriv_vector_dic, full_cov_mat_dic):

    """
    Get the Fisher matrix for a set of power spectra, summed over multipoles.

    At each multipole l, the derivatives of all the spectra in obs_arr with respect to
    a parameter form a vector dC_l/dp_i, and the Fisher matrix is
        F_ij = sum_l (dC_l/dp_i)^T  Cov_l^{-1}  (dC_l/dp_j),
    where Cov_l is the covariance of the spectra at that multipole. The covariance is
    inverted with a pseudo-inverse, and multipoles where the covariance is all zeros
    are skipped. The sum runs over each entry of ell, so ell should contain every
    multipole unless the covariance already accounts for the bin width.

    Parameters:
    ell: array - multipoles.
    params: list - parameter names. Sets the order of the rows/columns of the Fisher matrix.
    deriv_vector_dic: dict - derivatives of the spectra, keyed by parameter and then by
        spectrum name: deriv_vector_dic[param][spectrum] is an array with the same length
        as ell. Output format of get_camb_cl_and_derivatives().
    full_cov_mat_dic: dict - covariance matrix at each multipole stored in full_cov_mat_dic['cov_mat_dic'], keyed by the index of the
        multipole in ell. full_cov_mat_dic['obs_arr'] is the list of spectrum names in the data vector that are in the rows/columns of the covariance matrix.
        Output of get_obs_cov_mat().

    Returns:
    fisher_mat: 2D array (nparams x nparams) - Fisher matrix, in the order of params.

    See also:
    get_obs_cov_mat: computes full_cov_mat_dic.
    get_camb_cl_and_derivatives: computes the CMB power spectrum derivatives.
    get_sigma_of_a_parameter: extracts parameter errors from the Fisher matrix.
    combine_fisher: combines this with other Fisher matrices.
    """

    npar = len(params)
    fisher_mat = np.zeros([npar, npar])

    param_combinations = []
    for pcnt, p in enumerate(params):
        for pcnt2, p2 in enumerate(params):
            param_combinations.append([p, p2, pcnt, pcnt2])

    for lcntr, l in enumerate(ell):

        curr_cov = full_cov_mat_dic['cov_mat_dic'][lcntr]
        if np.sum(curr_cov) == 0.0:
            continue
        curr_inv_cov = np.linalg.inv(curr_cov)

        for (p, p2, pcnt, pcnt2) in param_combinations:

            curr_deriv_vector1 = []
            curr_deriv_vector2 = []
            for curr_obs in full_cov_mat_dic['obs_arr']:
                curr_deriv_vector1.append(deriv_vector_dic[p][curr_obs][lcntr])
                curr_deriv_vector2.append(deriv_vector_dic[p2][curr_obs][lcntr])

            curr_val = np.dot(
                curr_deriv_vector1, np.dot(curr_inv_cov, curr_deriv_vector2)
            )

            fisher_mat[pcnt2, pcnt] += curr_val

    return fisher_mat


def get_obs_vec_id(obs1, obs2, obsvecsplitter='', data_vector_dic=None):
    """
    Get the name of the spectrum formed by two observables.

    The name joins the two observable names, e.g. obs1 = 'T', obs2 = 'E' -> 'TE'.
    If data_vector_dic is given and that name is not one of its keys, the reversed
    name ('ET') is returned instead, so the cross-spectrum is found whichever order
    it was stored in.

    Parameters:
    obs1: str - name of the first observable (e.g. 'T').
    obs2: str - name of the second observable (e.g. 'E').
    obsvecsplitter: str - separator placed between the two names. Default: '' (no separator).
    data_vector_dic: dict - power spectra keyed by spectrum name. Used only to choose
        between obs1+obs2 and obs2+obs1. Default: None (always returns obs1+obs2).

    Returns:
    obsvecname: str - spectrum name, e.g. 'TE' (or 'ET' if only that is in data_vector_dic).
        Note: the reversed name is not itself checked, so if neither name is in
        data_vector_dic, the reversed name is returned and the lookup will fail later.

    See also:
    get_obs_cov_mat: uses this to find the spectra entering each covariance element.
    """

    obsvecname = '%s%s%s' % (obs1, obsvecsplitter, obs2)
    obsvecname_rev = '%s%s%s' % (obs2, obsvecsplitter, obs1)
    if data_vector_dic is not None:
        if obsvecname not in data_vector_dic:
            obsvecname = obsvecname_rev
    return obsvecname


def get_obs_cov_mat(
    ell, data_vector_dic, fsky_dic, noise_vector_dic=None, obs_arr=None
):

    """
    Get the Gaussian covariance matrix of a set of auto- and cross-spectra at each multipole.

    For spectra C_l^{AB} and C_l^{CD}, the covariance at multipole l is
        Cov(C_l^{AB}, C_l^{CD}) = [ C_l^{AC} C_l^{BD} + C_l^{AD} C_l^{BC} ]
                                  / ( (2l + 1) * sqrt(fsky_AB * fsky_CD) ),
    where noise is added to auto-spectra only (e.g. C_l^{AA} -> C_l^{AA} + N_l^{AA}).
    The covariance is per multipole (no bin-width factor delta_el), and noise between
    different observables is assumed uncorrelated.

    Each observable is one character (e.g. 'T', 'E', 'k' for CMB lensing, 'g' for galaxies),
    and each spectrum is named by joining two observables (e.g. 'TT', 'TE', 'kg').
    A spectrum and its reverse (e.g. 'TE' and 'ET') are treated as the same; whichever
    name is in data_vector_dic is used.

    Parameters:
    ell: array - multipoles.
    data_vector_dic: dict - signal power spectra, keyed by two-character spectrum name
        ('TT', 'TE', 'kg', ...). Each value is an array with the same length as ell.
        Must contain every spectrum needed by the covariance (e.g. for 'TE' x 'TE':
        'TT', 'EE' and 'TE').
    fsky_dic: dict - sky fraction for each spectrum, keyed by the same names as data_vector_dic.
    noise_vector_dic: dict - noise power spectra of the auto-spectra, keyed by spectrum name
        ('TT', 'EE', 'kk', ...), same length as ell. Spectra not in the dict get no noise.
        Default: None (no noise).
    obs_arr: list - spectrum names defining the data vector, in covariance-matrix order.
        Default: None, which uses every unique pair of the observables found in the keys of
        data_vector_dic (sorted alphabetically, e.g. ['EE', 'ET', 'TT']).

    Returns:
    full_cov_mat_dic: dict - full_cov_mat_dic['cov_mat_dic'] contains the covariance matrix (len(obs_arr) x len(obs_arr)) at each multipole,
        keyed by the index of the multipole in ell (not by the multipole value).
        full_cov_mat_dic['obs_arr'] contains the list of spectra/observables that went into the row/columns of the covariance matrix.

    See also:
    get_obs_vec_id: matches a spectrum name to its reversed form in data_vector_dic.
    get_fisher: takes full_cov_mat_dic as input to build the Fisher matrix.
    get_knox_errors: Knox errors for a single spectrum.
    """

    if obs_arr is None:
        tmp_obs_combs_arr = list(data_vector_dic.keys())
        data_arr = np.unique([list(oo) for oo in tmp_obs_combs_arr])
        obs_arr = np.unique(
            [
                ('%s%s' % (obs1, obs2))
                for cntr1, obs1 in enumerate(data_arr)
                for cntr2, obs2 in enumerate(data_arr)
                if cntr1 <= cntr2
            ]
        )

    if noise_vector_dic is None:
        noise_vector_dic = {}

    cov_mat_ndim = len(obs_arr)
    full_cov_mat_dic = {}
    full_cov_mat_dic['obs_arr'] = obs_arr
    full_cov_mat_dic['cov_mat_dic'] = {}
    for elcntr, elval in enumerate(ell):
        full_cov_mat = np.zeros((cov_mat_ndim, cov_mat_ndim))
        ##print(full_cov_mat); sys.exit()

        for cntr1, xy in enumerate(obs_arr):
            for cntr2, wz in enumerate(obs_arr):
                ##print(xy, wz); sys.exit()
                i, j = A, B = xy
                k, l = C, D = wz

                obsvec_AB = get_obs_vec_id(A, B, data_vector_dic=data_vector_dic)
                obsvec_CD = get_obs_vec_id(C, D, data_vector_dic=data_vector_dic)
                obsvec_AC = get_obs_vec_id(A, C, data_vector_dic=data_vector_dic)
                obsvec_BD = get_obs_vec_id(B, D, data_vector_dic=data_vector_dic)
                obsvec_AD = get_obs_vec_id(A, D, data_vector_dic=data_vector_dic)
                obsvec_BC = get_obs_vec_id(B, C, data_vector_dic=data_vector_dic)

                ##print(A, B, C, D, obsvec_AB, obsvec_CD, obsvec_AC, obsvec_BD, obsvec_AD, obsvec_BC); sys.exit()

                curr_data_val1 = data_vector_dic[obsvec_AC][elcntr]
                if A == C and obsvec_AC in noise_vector_dic:
                    curr_data_val1 += noise_vector_dic[obsvec_AC][elcntr]

                curr_data_val2 = data_vector_dic[obsvec_BD][elcntr]
                if B == D and obsvec_BD in noise_vector_dic:
                    curr_data_val2 += noise_vector_dic[obsvec_BD][elcntr]

                curr_data_val3 = data_vector_dic[obsvec_AD][elcntr]
                if A == D and obsvec_AD in noise_vector_dic:
                    curr_data_val3 += noise_vector_dic[obsvec_AD][elcntr]

                curr_data_val4 = data_vector_dic[obsvec_BC][elcntr]
                if B == C and obsvec_BC in noise_vector_dic:
                    curr_data_val4 += noise_vector_dic[obsvec_BC][elcntr]

                curr_fskyval = np.sqrt(fsky_dic[obsvec_AB] * fsky_dic[obsvec_CD])

                full_cov_mat[cntr1, cntr2] = (
                    curr_data_val1 * curr_data_val2 + curr_data_val3 * curr_data_val4
                ) / curr_fskyval

        full_cov_mat = full_cov_mat * (1 / (2 * elval + 1))
        full_cov_mat_dic['cov_mat_dic'][elcntr] = full_cov_mat

    return full_cov_mat_dic
