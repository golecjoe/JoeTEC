import numpy as np
from astropy.io import fits
from astropy.table import Table
import matplotlib.pyplot as plt
from pixell import enmap, enplot, reproject, utils, curvedsky,wcsutils 
from matplotlib import cm
from scipy.optimize import curve_fit,minimize
from scipy.linalg import sqrtm
from scipy.stats import mode
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
from astropy.nddata import Cutout2D
import matplotlib as mpl
import netCDF4 as nc
import camb
from camb import model, initialpower
import os
from scipy.ndimage import rotate
import emcee
import corner


from AnalysisFunctions import *

class Citlali_noise_analysis:
	def __init__(self,coadd_path,splits_paths):
		self.coadd_map = make_enmap_from_citlali_fits(coadd_path)
		self.numSplits = len(splits_paths)
		tmpsplits_maps = []
		for i in range(self.numSplits):
			(tmpsplits_maps).append(enmap.project(make_enmap_from_citlali_fits(splits_paths[i]),self.coadd_map.shape, self.coadd_map.wcs))
		self.splits_maps = tmpsplits_maps

		difference_maps_list_tmp = []
		for i in range(self.numSplits):
			difftmp = self.coadd_map - self.splits_maps[i]
			difference_maps_list_tmp.append(difftmp)
		self.difference_maps = difference_maps_list_tmp

	def make_square_mask(self,sidelength_deg,apod_size_deg = None, centervals=None, custombounds = None):
		opos0 = (self.coadd_map).posmap()
		dec0, ra0 = opos0[0,:,:],  opos0[1,:,:]
	
		# get centers
		if centervals is not None:
			ra_cent0 = np.deg2rad(centervals[0])
			dec_cent0 = np.deg2rad(centervals[1])
		else:
			ra_cent0 = np.mean(ra0)
			dec_cent0 = np.mean(dec0)
		mask_map = enmap.ones((self.coadd_map).shape, wcs=(self.coadd_map).wcs)
	
		if custombounds is not None:
			declower = custombounds[0]
			decupper = custombounds[1]
			raleft = custombounds[2]
			raright = custombounds[3]
		else:
			declower = dec_cent0 - np.deg2rad(sidelength_deg/2.)
			decupper = dec_cent0 + np.deg2rad(sidelength_deg/2.)
			raleft = ra_cent0 - np.deg2rad(sidelength_deg/2.)
			raright = ra_cent0 + np.deg2rad(sidelength_deg/2.)
		mask_map[np.where(dec0<declower)] = 0
		mask_map[np.where(dec0>decupper)] = 0
		mask_map[np.where(ra0<raleft)] = 0
		mask_map[np.where(ra0>raright)] = 0
		if apod_size_deg is not None:
			mask_map = enmap.apod_mask(mask_map, width=np.deg2rad(apod_size_deg))
		self.mask = mask_map


	def get_2D_power_spectra(self):
		try:
			tmpmask = self.mask
		except:
			print('self.mask is not set. Using no mask')
			tmpmask = enmap.ones(self.coadd_map.shape,wcs=self.coadd_map.wcs)
		k_d = enmap.fft(tmpmask * self.difference_maps, normalize = 'phys')
		self.k_d_maps = k_d
		n = len(k_d)
		
		# Extract I, Q, U components    
		ka_map = k_d[:]
		kb_map = k_d[:]
		
		# Get squared apodization
		w2 = np.mean(tmpmask**2)
		
		# Note the denominator is n*(n-1)
		power = 1/n/(n-1) * enmap.samewcs(np.sum(ka_map * np.conj(kb_map), axis = 0), ka_map)
		
		# As in previous notebooks, "correct" the power level with this apodization factor
		powerspec_2D = np.real(power) / w2
		self.powerspec_2D = powerspec_2D
	def bin_spec(self,lmin,lmax,bin_size):
		try:
			tmp2dspec = self.powerspec_2D
			modlmap = self.coadd_map.modlmap()
		
			# Define the bins and bin centers
			bins = np.arange(lmin, lmax, bin_size)
			centers = (bins[1:] + bins[:-1])/2.
		
			# Bin the power spectrum 
			digitized = np.digitize(np.ndarray.flatten(modlmap), bins, right=True)
			binned = np.bincount(digitized, tmp2dspec.reshape(-1))[1:-1]/np.bincount(digitized)[1:-1]
			self.binned_PowerSpec = [centers,binned]
		except:
			print('No 2D powerspectrum set. running get_2D_power_spectra() first')
			self.get_2D_power_spectra()
			tmp2dspec = self.powerspec_2D
			modlmap = self.coadd_map.modlmap()
		
			# Define the bins and bin centers
			bins = np.arange(lmin, lmax, bin_size)
			centers = (bins[1:] + bins[:-1])/2.
		
			# Bin the power spectrum 
			digitized = np.digitize(np.ndarray.flatten(modlmap), bins, right=True)
			binned = np.bincount(digitized, tmp2dspec.reshape(-1))[1:-1]/np.bincount(digitized)[1:-1]
			self.binned_PowerSpec = [centers,binned]

	def plot_2D_spectrum(self,plot_vmin=None,plot_vmax=None,use_log=False,save_fig_name=None):
		try:
			tmppowerspec = enmap.enmap(enmap.fftshift(self.powerspec_2D[:,:]),wcs=enmap.lwcs(self.coadd_map.shape, self.coadd_map.wcs))
		except:
			print('2D power spec not set. Running those')
			self.get_2D_power_spectra()
			tmppowerspec = enmap.enmap(enmap.fftshift(self.powerspec_2D[:,:]),wcs=enmap.lwcs(self.coadd_map.shape, self.coadd_map.wcs))
		corners_tmp = np.rad2deg(enmap.corners(tmppowerspec.shape,tmppowerspec.wcs))
		imextent_tmp = [corners_tmp[1,1],corners_tmp[0,1],corners_tmp[0,0],corners_tmp[1,0]]
		fig=plt.figure(figsize=(8,8))
		if use_log:
			im = plt.imshow(np.log10(tmppowerspec),extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		else:
			im = plt.imshow(tmppowerspec,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.xticks(fontsize=10)
		plt.yticks(fontsize=10)
		plt.xlabel(r'$\ell_x$',fontsize=12)
		plt.ylabel(r'$\ell_y$',fontsize=12)
		cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.7])
		cbar = fig.colorbar(im, cax=cbar_ax)
		if use_log:
			cbar.set_label(label=r'Log$_{10}\;N_\ell$',rotation=270,labelpad=15,fontsize=14)
		else:
			cbar.set_label(label=r'$N_\ell$',rotation=270,labelpad=15,fontsize=14)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		
		plt.show()


def delta_I_per_y_tSZ(nu,Tcmb=2.7255):
	# nu is a frequency in GHz
	# Tcmb is the CMB temperature in Kelvin

	# returns the shift in CMB flux due to tSZ in units of MJy/sr per Compton-y
	def g(nu):
		Tcmb=2.7255
		planckconst = 6.626e-34 # J/Hz
		kB = 1.381e-23 # J/K
		x = planckconst*nu*1E9/(kB*Tcmb)
		firstterm = ((x**4*np.exp(x))/(np.exp(x)-1)**2)
		secondterm = ((x*((np.exp(x)+1)/(np.exp(x)-1)))-4)
		return firstterm*secondterm
	I0 = 270.33*(Tcmb/2.7255)**3 #MJy/sr
	gval = g(nu)
	
	return I0*gval

def delta_I_per_y_kSZ(nu,Tcmb=2.7255):
	# nu is a frequency in GHz
	# Tcmb is the CMB temperature in Kelvin

	# returns the shift in CMB flux due to kSZ in units of MJy/sr per Compton-y
	I0 = 270.33*(Tcmb/2.7255)**3 #MJy/sr
	planckconst = 6.626e-34 # J/Hz
	kB = 1.381e-23 # J/K
	x = planckconst*nu*1E9/(kB*Tcmb)
	secondterm = ((x**4*np.exp(x))/(np.exp(x)-1)**2)
	
	return -I0*secondterm

def H(z,omegaM=0.3,omegaDE=0.7,H0=70.):
	# z is a redshift
	# omegaM is the matter energy density 
	# omegaDE is the Dark Energy energy density
	# H0 is the Hubble parameter at a redshift of 0 (today)

	# returns the hubble parameter at a given redshift
	return H0*np.sqrt((omegaM*(1+z)**3)+omegaDE)

def ang_diam_dist(z,omegaM=0.3,omegaDE=0.7,H0=70.):
	# z is a redshift
	# omegaM is the matter energy density 
	# omegaDE is the Dark Energy energy density
	# H0 is the Hubble parameter at a redshift of 0 (today)

	# returns the angular diameter distance at a given redshift
	c = 3E5 #km/s
	def integ4diamdist(z,omegaM=0.3,omegaDE=0.7,H0=70.):
		return 1/(H(z,omegaM=omegaM,omegaDE=omegaDE,H0=H0))

	integval = quad(integ4diamdist, 0, z, args=(omegaM,omegaDE,H0))

	return (c/(1+z))*integval[0]


class Cluster_Omega500:
	# A class that will read in the fits file output from the omega500 simulation 
	# it will convert all of the 5 fits images into pixell enmaps 
	# it will also contain a method to output those pixell enmaps 

	def __init__(self,fitsfilepath):
		hdul = fits.open(fitsfilepath)
		pixellwcs = wcsutils.build((hdul[1].header['CRVAL1A'],hdul[1].header['CRVAL2A']), res=hdul[1].header['CDELT1A'], shape=hdul[1].data.shape, system='tan')
		self.original_header = hdul[1].header
		self.original_maps = {}
		self.original_map_shape = hdul[0].data.shape
		self.original_maps['xray_emissivity'] =enmap.enmap(hdul[0].data, wcs=pixellwcs)
		self.original_maps['tSZ'] =enmap.enmap(hdul[1].data, wcs=pixellwcs)
		self.original_maps['total_density'] =enmap.enmap(hdul[2].data, wcs=pixellwcs)
		self.original_maps['temperature'] =enmap.enmap(hdul[3].data, wcs=pixellwcs)
		self.original_maps['kSZ'] =enmap.enmap(hdul[4].data, wcs=pixellwcs)
		hdul.close()

	def make_cmb_map(self,testmap,randseed=None):
		if hasattr(self, 'powerspec_cls'):
			CMBMap = enmap.rand_map(testmap.shape, testmap.wcs, self.powerspec_cls, scalar=False, seed=randseed, pixel_units=True)
			self.cmb_map = CMBMap
		else:
			print('No CMB Power Spectrum Saved. Running CAMB. This takes a second...')
			# first get the power spectrum from CAMB
			# I'm setting a relatively large ell max
			lmaxvar = 36000
			#Set up a new set of parameters for CAMB
			#The defaults give one massive neutrino and helium set using BBN consistency
			pars = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0, tau=0.06,  
								   As=2e-9, ns=0.965, halofit_version='mead', lmax=lmaxvar)
			results = camb.get_results(pars)
			powers =results.get_cmb_power_spectra(pars, CMB_unit='muK')
			unlensedCL=powers['unlensed_scalar']
			modcls = unlensedCL[:,0]*2*np.pi/(np.arange(unlensedCL[:,0].size)*(np.arange(unlensedCL[:,0].size)+1))
			modcls[0] = 0
			modcls[1] = 0
			self.powerspec_cls = modcls
			CMBMap = enmap.rand_map(testmap.shape, testmap.wcs, self.powerspec_cls, scalar=False, seed=randseed, pixel_units=True)
			self.cmb_map = CMBMap



	
	def make_toltec_simu_inputs(self,new_redshift,new_RA=None,new_DEC=None,a2000_FWHM = 10.,a1400_FWHM=6.,a1100_FWHM=5.,add_cmb = False,random_seed = None):
		if new_RA is not None:
			newRA = new_RA
		else:
			newRA = self.original_header['CRVAL1A']
		if new_DEC is not None:
			newDEC= new_DEC
		else:
			newDEC = self.original_header['CRVAL2A']
		#first gotta calculate the new angular size of the clusters 
		new_cdelt_val = self.original_header['CDELT1A']*(ang_diam_dist(self.original_header['redshift'],omegaM=0.3,omegaDE=0.7,H0=70.)/ang_diam_dist(new_redshift,omegaM=0.3,omegaDE=0.7,H0=70.))
		new_pixellwcs = wcsutils.build((newRA,newDEC), res=new_cdelt_val, shape=self.original_map_shape, system='tan')
		
		Ifac_150_tSZ = delta_I_per_y_tSZ(150.,Tcmb=2.7255)
		Ifac_150_kSZ = delta_I_per_y_kSZ(150.,Tcmb=2.7255)
		
		Ifac_220_tSZ = delta_I_per_y_tSZ(220.,Tcmb=2.7255)
		Ifac_220_kSZ = delta_I_per_y_kSZ(220.,Tcmb=2.7255)
		
		Ifac_280_tSZ = delta_I_per_y_tSZ(280.,Tcmb=2.7255)
		Ifac_280_kSZ = delta_I_per_y_kSZ(280.,Tcmb=2.7255)

		map_150 = (self.original_maps['tSZ']*Ifac_150_tSZ)+(self.original_maps['kSZ']*Ifac_150_kSZ)
		map_220 = (self.original_maps['tSZ']*Ifac_220_tSZ)+(self.original_maps['kSZ']*Ifac_220_kSZ)
		map_280 = (self.original_maps['tSZ']*Ifac_280_tSZ)+(self.original_maps['kSZ']*Ifac_280_kSZ)

		a2000_map_new = enmap.enmap(map_150[:,:], wcs=new_pixellwcs)
		a1400_map_new = enmap.enmap(map_220[:,:], wcs=new_pixellwcs)
		a1100_map_new = enmap.enmap(map_280[:,:], wcs=new_pixellwcs)

		if add_cmb:
			if not hasattr(self, 'cmb_map'):
				print('No CMB Map Saved. Generating CMB Map.')
				self.make_cmb_map(a2000_map_new,randseed=random_seed)
			t_k = 1. * u.uK
			uK2MJypersr_a2000 =(t_k.to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(150 * u.GHz))).value
			uK2MJypersr_a1400 =(t_k.to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(220 * u.GHz))).value
			uK2MJypersr_a1100 =(t_k.to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(280 * u.GHz))).value

			a2000_map_new += (self.cmb_map*uK2MJypersr_a2000)
			a1400_map_new += (self.cmb_map*uK2MJypersr_a1400)
			a1100_map_new += (self.cmb_map*uK2MJypersr_a1100)
		
		Xray_map_new = enmap.enmap(self.original_maps['xray_emissivity'] , wcs=new_pixellwcs)
		tSZ_map_new = enmap.enmap(self.original_maps['tSZ'], wcs=new_pixellwcs)
		totaldesnity_map_new = enmap.enmap(self.original_maps['total_density'], wcs=new_pixellwcs)
		kT_map_new = enmap.enmap(self.original_maps['temperature'], wcs=new_pixellwcs)
		kSZ_map_new = enmap.enmap(self.original_maps['kSZ'], wcs=new_pixellwcs)

		self.new_maps = {}
		self.new_maps['xray_emissivity'] = Xray_map_new
		self.new_maps['tSZ'] = tSZ_map_new
		self.new_maps['total_density'] = totaldesnity_map_new
		self.new_maps['temperature'] = kT_map_new
		self.new_maps['kSZ'] = kSZ_map_new

		self.input_maps = {}
		self.input_maps['a2000'] = enmap.smooth_gauss(a2000_map_new,np.deg2rad(a2000_FWHM/3600.)/2.355)
		self.input_maps['a1400'] = enmap.smooth_gauss(a1400_map_new,np.deg2rad(a1400_FWHM/3600.)/2.355)
		self.input_maps['a1100'] = enmap.smooth_gauss(a1100_map_new,np.deg2rad(a1100_FWHM/3600.)/2.355)

	def make_simu_fits(self,fname,fudge_factor=1.):
		primary_hdu = fits.PrimaryHDU(None,header=self.input_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I = fits.ImageHDU(self.input_maps['a1100'][:,:]*fudge_factor,header=self.input_maps['a1100'].wcs.to_header())
		image_hdu_a1100_Q = fits.ImageHDU(None)
		image_hdu_a1100_U = fits.ImageHDU(None)
		image_hdu_a1100_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1100_I.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_Q.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1100_Q.header['EXTNAME'] = ('A1100_Q','extension name')
		image_hdu_a1100_Q.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1100_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_U.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1100_U.header['EXTNAME'] = ('A1100_U','extension name')
		image_hdu_a1100_U.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1100_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_I = fits.ImageHDU(self.input_maps['a1400'][:,:]*fudge_factor,header=self.input_maps['a1400'].wcs.to_header())
		image_hdu_a1400_Q = fits.ImageHDU(None)
		image_hdu_a1400_U = fits.ImageHDU(None)
		
		image_hdu_a1400_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1400_I.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_Q.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1400_Q.header['EXTNAME'] = ('A1400_Q','extension name')
		image_hdu_a1400_Q.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1400_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_U.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a1400_U.header['EXTNAME'] = ('A1400_U','extension name')
		image_hdu_a1400_U.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1400_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_I = fits.ImageHDU(self.input_maps['a2000'][:,:]*fudge_factor,header=self.input_maps['a2000'].wcs.to_header())
		image_hdu_a2000_Q = fits.ImageHDU(None)
		image_hdu_a2000_U = fits.ImageHDU(None)
		
		image_hdu_a2000_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a2000_I.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_Q.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a2000_Q.header['EXTNAME'] = ('A2000_Q','extension name')
		image_hdu_a2000_Q.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a2000_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_U.header['RADESYS'] = (self.original_header['RADESYSA'],'Equatorial coordinate system')
		image_hdu_a2000_U.header['EXTNAME'] = ('A2000_U','extension name')
		image_hdu_a2000_U.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a2000_U.header['SIGUNIT'] = ('MJy/sr','Map units')
						
		hdul_save = fits.HDUList([primary_hdu, image_hdu_a1100_I, image_hdu_a1100_Q,image_hdu_a1100_U,image_hdu_a1400_I,image_hdu_a1400_Q,image_hdu_a1400_U,image_hdu_a2000_I,image_hdu_a2000_Q,image_hdu_a2000_U])
		hdul_save.writeto(fname,overwrite=True)



class WhiteNoiseMapGenerator:
	# this class will make a map of pure white noise

	def __init__(self,map_size_deg,pix_size_deg,wn_level_uKcmb,map_center=[0,0],wcs_system='tan',randseed=None):
		self.map_size = map_size_deg
		self.pix_size = pix_size_deg
		self.white_noise_level = wn_level_uKcmb
		self.map_center = map_center
		self.wcs_system = wcs_system
		self.random_seed = randseed
		self.Npix = int(map_size_deg/pix_size_deg)
		self.max_ell = int(180./(pix_size_deg/(2*np.pi)))+1

	def generate_wcs(self):
		midval = int(self.Npix/2.)
		testwcs = wcsutils.build(self.map_center, res=self.pix_size,system=self.wcs_system)
		testwcs.wcs.crpix[0] = midval
		testwcs.wcs.crpix[1] = midval

		self.map_wcs = testwcs 

	def generate_whitenoise_powerspec(self):
		self.white_ps = (self.white_noise_level**2)*np.ones(self.max_ell)
	def generate_whitenoise_map(self):
		self.whitenoise_map = enmap.rand_map([self.Npix,self.Npix], self.map_wcs, self.white_ps,seed=self.random_seed)

	def generate_simu_input_maps(self,a2000_FWHM=10.,a1400_FWHM=6.,a1100_FWHM=5.):
		uK2MJypersr_a2000 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(150 * u.GHz))).value
		uK2MJypersr_a1400 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(220 * u.GHz))).value
		uK2MJypersr_a1100 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(280 * u.GHz))).value

		self.unsmoothed_maps = {}
		self.unsmoothed_maps['a2000'] = self.whitenoise_map*uK2MJypersr_a2000
		self.unsmoothed_maps['a1400'] = self.whitenoise_map*uK2MJypersr_a1400
		self.unsmoothed_maps['a1100'] = self.whitenoise_map*uK2MJypersr_a1100

		self.input_maps = {}
		self.input_maps['a2000'] = enmap.smooth_gauss(self.whitenoise_map*uK2MJypersr_a2000,np.deg2rad(a2000_FWHM/3600.)/2.355)
		self.input_maps['a1400'] = enmap.smooth_gauss(self.whitenoise_map*uK2MJypersr_a1400,np.deg2rad(a1400_FWHM/3600.)/2.355)
		self.input_maps['a1100'] = enmap.smooth_gauss(self.whitenoise_map*uK2MJypersr_a1100,np.deg2rad(a1100_FWHM/3600.)/2.355)

	def make_simu_fits(self,fudge_factor=1.):
		primary_hdu = fits.PrimaryHDU(None,header=self.input_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I = fits.ImageHDU(self.input_maps['a1100'][:,:]*fudge_factor,header=self.input_maps['a1100'].wcs.to_header())
		image_hdu_a1100_Q = fits.ImageHDU(None)
		image_hdu_a1100_U = fits.ImageHDU(None)
		image_hdu_a1100_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_Q.header['EXTNAME'] = ('A1100_Q','extension name')
		image_hdu_a1100_Q.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1100_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_U.header['EXTNAME'] = ('A1100_U','extension name')
		image_hdu_a1100_U.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1100_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_I = fits.ImageHDU(self.input_maps['a1400'][:,:]*fudge_factor,header=self.input_maps['a1400'].wcs.to_header())
		image_hdu_a1400_Q = fits.ImageHDU(None)
		image_hdu_a1400_U = fits.ImageHDU(None)
		
		image_hdu_a1400_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_Q.header['EXTNAME'] = ('A1400_Q','extension name')
		image_hdu_a1400_Q.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1400_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_U.header['EXTNAME'] = ('A1400_U','extension name')
		image_hdu_a1400_U.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1400_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_I = fits.ImageHDU(self.input_maps['a2000'][:,:]*fudge_factor,header=self.input_maps['a2000'].wcs.to_header())
		image_hdu_a2000_Q = fits.ImageHDU(None)
		image_hdu_a2000_U = fits.ImageHDU(None)
		
		image_hdu_a2000_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_Q.header['EXTNAME'] = ('A2000_Q','extension name')
		image_hdu_a2000_Q.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a2000_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_U.header['EXTNAME'] = ('A2000_U','extension name')
		image_hdu_a2000_U.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a2000_U.header['SIGUNIT'] = ('MJy/sr','Map units')
						
		self.hdul_save = fits.HDUList([primary_hdu, image_hdu_a1100_I, image_hdu_a1100_Q,image_hdu_a1100_U,image_hdu_a1400_I,image_hdu_a1400_Q,image_hdu_a1400_U,image_hdu_a2000_I,image_hdu_a2000_Q,image_hdu_a2000_U])

		primary_hdu_unsmooth = fits.PrimaryHDU(None,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1100'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		image_hdu_a1100_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I_unsmooth.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I_unsmooth.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a1400_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1400'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1400'].wcs.to_header())
		image_hdu_a1400_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I_unsmooth.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I_unsmooth.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a2000_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a2000'][:,:]*fudge_factor,header=self.unsmoothed_maps['a2000'].wcs.to_header())
		image_hdu_a2000_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I_unsmooth.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I_unsmooth.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		self.hdul_save_unsmooth = fits.HDUList([primary_hdu_unsmooth, image_hdu_a1100_I_unsmooth,image_hdu_a1400_I_unsmooth,image_hdu_a2000_I_unsmooth])

	def make_simulation_input(self,simuIDnum,path4files=''):
		if not(hasattr(self,'map_wcs')):
			self.generate_wcs()
		if not(hasattr(self,'white_ps')):
			self.generate_whitenoise_powerspec()
		if not(hasattr(self,'whitenoise_map')):
			self.generate_whitenoise_map()
		if not(hasattr(self,'input_maps')):
			self.generate_simu_input_maps()
		if not(hasattr(self,'hdul_save')):
			self.make_simu_fits()
		tmppath = path4files+'simu'+simuIDnum+'_whitenoise'
		if not os.path.isdir(tmppath):
			os.mkdir(tmppath)

		self.hdul_save.writeto(tmppath+'/simu'+simuIDnum+'_whitenoise_map.fits',overwrite=True)
		self.hdul_save_unsmooth.writeto(tmppath+'/simu'+simuIDnum+'_whitenoise_maps_unsmoothed.fits',overwrite=True)

		np.savetxt(tmppath+'/simu'+simuIDnum+'_whitenoise_powerspec.csv',self.white_ps)

		f = open(tmppath+'/simu'+simuIDnum+'_whitenoise_info.txt', 'w')
		L = ['simuID '+simuIDnum+'\n', 'Map Size (deg) '+str(self.map_size)+'\n','Pix Size (deg) '+str(self.pix_size)+'\n','White Noise Level (uK_cmb) '+str(self.white_noise_level)+'\n','Map Center '+str(self.map_center)+'\n','WCS System '+self.wcs_system+'\n']

		f.writelines(L)
		if self.random_seed is not None:
			f.write('Random Seed '+self.random_seed)
		else:
			f.write('Random Seed None')
		f.close()

class PinkNoiseMapGenerator:
	# this class will make a map of pure pink noise

	def __init__(self,map_size_deg,pix_size_deg,pn_level_at_ellknee_uKcmb,ell_knee,spec_index,map_center=[0,0],wcs_system='tan',randseed=None):
		self.map_size = map_size_deg
		self.pix_size = pix_size_deg
		self.pink_noise_level = pn_level_at_ellknee_uKcmb
		self.ell_knee = ell_knee
		self.spectral_index = spec_index
		self.map_center = map_center
		self.wcs_system = wcs_system
		self.random_seed = randseed
		self.Npix = int(map_size_deg/pix_size_deg)
		self.max_ell = int(180./(pix_size_deg/(2*np.pi)))+1

	def generate_wcs(self):
		midval = int(self.Npix/2.)
		testwcs = wcsutils.build(self.map_center, res=self.pix_size,system=self.wcs_system)
		testwcs.wcs.crpix[0] = midval
		testwcs.wcs.crpix[1] = midval

		self.map_wcs = testwcs 

	def generate_pinknoise_powerspec(self):
		ell_array = np.arange(self.max_ell)
		pn_spec = np.empty(ell_array.size)
		pn_spec[1:] = (self.pink_noise_level**2)*(self.ell_knee/ell_array[1:])**self.spectral_index
		pn_spec[0],pn_spec[1] = 0,0
		self.pinknoise_spec = pn_spec
	def generate_pinknoise_map(self):
		self.pinknoise_map = enmap.rand_map([self.Npix,self.Npix], self.map_wcs, self.pinknoise_spec,seed=self.random_seed)

	def generate_simu_input_maps(self,a2000_FWHM=10.,a1400_FWHM=6.,a1100_FWHM=5.):
		uK2MJypersr_a2000 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(150 * u.GHz))).value
		uK2MJypersr_a1400 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(220 * u.GHz))).value
		uK2MJypersr_a1100 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(280 * u.GHz))).value
		self.unsmoothed_maps = {}
		self.unsmoothed_maps['a2000'] = self.pinknoise_map*uK2MJypersr_a2000
		self.unsmoothed_maps['a1400'] = self.pinknoise_map*uK2MJypersr_a1400
		self.unsmoothed_maps['a1100'] = self.pinknoise_map*uK2MJypersr_a1100
		self.input_maps = {}
		self.input_maps['a2000'] = enmap.smooth_gauss(self.pinknoise_map*uK2MJypersr_a2000,np.deg2rad(a2000_FWHM/3600.)/2.355)
		self.input_maps['a1400'] = enmap.smooth_gauss(self.pinknoise_map*uK2MJypersr_a1400,np.deg2rad(a1400_FWHM/3600.)/2.355)
		self.input_maps['a1100'] = enmap.smooth_gauss(self.pinknoise_map*uK2MJypersr_a1100,np.deg2rad(a1100_FWHM/3600.)/2.355)

	def make_simu_fits(self,fudge_factor=1.):
		primary_hdu = fits.PrimaryHDU(None,header=self.input_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I = fits.ImageHDU(self.input_maps['a1100'][:,:]*fudge_factor,header=self.input_maps['a1100'].wcs.to_header())
		image_hdu_a1100_Q = fits.ImageHDU(None)
		image_hdu_a1100_U = fits.ImageHDU(None)
		image_hdu_a1100_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_Q.header['EXTNAME'] = ('A1100_Q','extension name')
		image_hdu_a1100_Q.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1100_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_U.header['EXTNAME'] = ('A1100_U','extension name')
		image_hdu_a1100_U.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1100_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_I = fits.ImageHDU(self.input_maps['a1400'][:,:]*fudge_factor,header=self.input_maps['a1400'].wcs.to_header())
		image_hdu_a1400_Q = fits.ImageHDU(None)
		image_hdu_a1400_U = fits.ImageHDU(None)
		
		image_hdu_a1400_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_Q.header['EXTNAME'] = ('A1400_Q','extension name')
		image_hdu_a1400_Q.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1400_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_U.header['EXTNAME'] = ('A1400_U','extension name')
		image_hdu_a1400_U.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1400_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_I = fits.ImageHDU(self.input_maps['a2000'][:,:]*fudge_factor,header=self.input_maps['a2000'].wcs.to_header())
		image_hdu_a2000_Q = fits.ImageHDU(None)
		image_hdu_a2000_U = fits.ImageHDU(None)
		
		image_hdu_a2000_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_Q.header['EXTNAME'] = ('A2000_Q','extension name')
		image_hdu_a2000_Q.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a2000_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_U.header['EXTNAME'] = ('A2000_U','extension name')
		image_hdu_a2000_U.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a2000_U.header['SIGUNIT'] = ('MJy/sr','Map units')
						
		self.hdul_save = fits.HDUList([primary_hdu, image_hdu_a1100_I, image_hdu_a1100_Q,image_hdu_a1100_U,image_hdu_a1400_I,image_hdu_a1400_Q,image_hdu_a1400_U,image_hdu_a2000_I,image_hdu_a2000_Q,image_hdu_a2000_U])

		primary_hdu_unsmooth = fits.PrimaryHDU(None,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1100'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		image_hdu_a1100_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I_unsmooth.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I_unsmooth.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a1400_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1400'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1400'].wcs.to_header())
		image_hdu_a1400_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I_unsmooth.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I_unsmooth.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a2000_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a2000'][:,:]*fudge_factor,header=self.unsmoothed_maps['a2000'].wcs.to_header())
		image_hdu_a2000_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I_unsmooth.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I_unsmooth.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		self.hdul_save_unsmooth = fits.HDUList([primary_hdu_unsmooth, image_hdu_a1100_I_unsmooth,image_hdu_a1400_I_unsmooth,image_hdu_a2000_I_unsmooth])

	def make_simulation_input(self,simuIDnum,path4files=''):
		if not(hasattr(self,'map_wcs')):
			self.generate_wcs()
		if not(hasattr(self,'pinknoise_spec')):
			self.generate_pinknoise_powerspec()
		if not(hasattr(self,'pinknoise_map')):
			self.generate_pinknoise_map()
		if not(hasattr(self,'input_maps')):
			self.generate_simu_input_maps()
		if not(hasattr(self,'hdul_save')):
			self.make_simu_fits()
		tmppath = path4files+'simu'+simuIDnum+'_pinknoise'
		if not os.path.isdir(tmppath):
			os.mkdir(tmppath)

		self.hdul_save.writeto(tmppath+'/simu'+simuIDnum+'_pinknoise_map.fits',overwrite=True)
		self.hdul_save_unsmooth.writeto(tmppath+'/simu'+simuIDnum+'_pinknoise_map_unsmoothed.fits',overwrite=True)

		np.savetxt(tmppath+'/simu'+simuIDnum+'_pinknoise_powerspec.csv',self.pinknoise_spec)

		f = open(tmppath+'/simu'+simuIDnum+'_pinknoise_info.txt', 'w')
		L = ['simuID '+simuIDnum+'\n', 'Map Size (deg) '+str(self.map_size)+'\n','Pix Size (deg) '+str(self.pix_size)+'\n','Pink Noise Level at ell knee (uK_cmb) '+str(self.pink_noise_level)+'\n','ell Knee '+str(self.ell_knee)+'\n','Spectral Index '+str(self.spectral_index)+'\n','Map Center '+str(self.map_center)+'\n','WCS System '+self.wcs_system+'\n']

		f.writelines(L)
		if self.random_seed is not None:
			f.write('Random Seed '+self.random_seed)
		else:
			f.write('Random Seed None')
		f.close()

class CMBMapGenerator:
	# this class will make a CMB map

	def __init__(self,map_size_deg,pix_size_deg,map_center=[0,0],wcs_system='tan',randseed=None):
		self.map_size = map_size_deg
		self.pix_size = pix_size_deg
		self.map_center = map_center
		self.wcs_system = wcs_system
		self.random_seed = randseed
		self.Npix = int(map_size_deg/pix_size_deg)
		self.max_ell = int(180./((1.9/60.)/(2*np.pi)))+1

	def generate_wcs(self):
		midval = int(self.Npix/2.)
		testwcs = wcsutils.build(self.map_center, res=self.pix_size,system=self.wcs_system)
		testwcs.wcs.crpix[0] = midval
		testwcs.wcs.crpix[1] = midval

		self.map_wcs = testwcs 

	def generate_CMB_powerspec(self):
		print('Running CAMB. This takes a second...')
		# first get the power spectrum from CAMB
		# I'm setting a relatively large ell max
		lmaxvar = self.max_ell
		#Set up a new set of parameters for CAMB
		#The defaults give one massive neutrino and helium set using BBN consistency
		pars = camb.set_params(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0, tau=0.06,  
							   As=2e-9, ns=0.965, halofit_version='mead', lmax=lmaxvar)
		results = camb.get_results(pars)
		powers =results.get_cmb_power_spectra(pars, CMB_unit='muK',raw_cl=True)
		unlensedCL=powers['unlensed_scalar']
		modcls = unlensedCL[:,0]
		modcls[0] = 0
		modcls[1] = 0
		self.CMB_powerspec_cls = modcls
	def generate_CMB_map(self):
		self.CMB_map = enmap.rand_map([self.Npix,self.Npix], self.map_wcs, self.CMB_powerspec_cls,seed=self.random_seed)

	def generate_simu_input_maps(self,a2000_FWHM=10.,a1400_FWHM=6.,a1100_FWHM=5.):
		uK2MJypersr_a2000 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(150 * u.GHz))).value
		uK2MJypersr_a1400 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(220 * u.GHz))).value
		uK2MJypersr_a1100 =((1*u.uK).to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(280 * u.GHz))).value
		self.unsmoothed_maps = {}
		self.unsmoothed_maps['a2000'] = self.CMB_map*uK2MJypersr_a2000
		self.unsmoothed_maps['a1400'] = self.CMB_map*uK2MJypersr_a1400
		self.unsmoothed_maps['a1100'] = self.CMB_map*uK2MJypersr_a1100
		self.input_maps = {}
		self.input_maps['a2000'] = enmap.smooth_gauss(self.CMB_map*uK2MJypersr_a2000,np.deg2rad(a2000_FWHM/3600.)/2.355)
		self.input_maps['a1400'] = enmap.smooth_gauss(self.CMB_map*uK2MJypersr_a1400,np.deg2rad(a1400_FWHM/3600.)/2.355)
		self.input_maps['a1100'] = enmap.smooth_gauss(self.CMB_map*uK2MJypersr_a1100,np.deg2rad(a1100_FWHM/3600.)/2.355)

	def make_simu_fits(self,fudge_factor=1.):
		primary_hdu = fits.PrimaryHDU(None,header=self.input_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I = fits.ImageHDU(self.input_maps['a1100'][:,:]*fudge_factor,header=self.input_maps['a1100'].wcs.to_header())
		image_hdu_a1100_Q = fits.ImageHDU(None)
		image_hdu_a1100_U = fits.ImageHDU(None)
		image_hdu_a1100_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_Q.header['EXTNAME'] = ('A1100_Q','extension name')
		image_hdu_a1100_Q.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1100_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		image_hdu_a1100_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_U.header['EXTNAME'] = ('A1100_U','extension name')
		image_hdu_a1100_U.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1100_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_I = fits.ImageHDU(self.input_maps['a1400'][:,:]*fudge_factor,header=self.input_maps['a1400'].wcs.to_header())
		image_hdu_a1400_Q = fits.ImageHDU(None)
		image_hdu_a1400_U = fits.ImageHDU(None)
		
		image_hdu_a1400_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_Q.header['EXTNAME'] = ('A1400_Q','extension name')
		image_hdu_a1400_Q.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a1400_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a1400_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_U.header['EXTNAME'] = ('A1400_U','extension name')
		image_hdu_a1400_U.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a1400_U.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_I = fits.ImageHDU(self.input_maps['a2000'][:,:]*fudge_factor,header=self.input_maps['a2000'].wcs.to_header())
		image_hdu_a2000_Q = fits.ImageHDU(None)
		image_hdu_a2000_U = fits.ImageHDU(None)
		
		image_hdu_a2000_I.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_Q.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_Q.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_Q.header['EXTNAME'] = ('A2000_Q','extension name')
		image_hdu_a2000_Q.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_Q.header['STOKES'] = ('Q','Stokes Parameter')
		image_hdu_a2000_Q.header['SIGUNIT'] = ('MJy/sr','Map units')
		
		image_hdu_a2000_U.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_U.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_U.header['EXTNAME'] = ('A2000_U','extension name')
		image_hdu_a2000_U.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_U.header['STOKES'] = ('U','Stokes Parameter')
		image_hdu_a2000_U.header['SIGUNIT'] = ('MJy/sr','Map units')
						
		self.hdul_save = fits.HDUList([primary_hdu, image_hdu_a1100_I, image_hdu_a1100_Q,image_hdu_a1100_U,image_hdu_a1400_I,image_hdu_a1400_Q,image_hdu_a1400_U,image_hdu_a2000_I,image_hdu_a2000_Q,image_hdu_a2000_U])

		primary_hdu_unsmooth = fits.PrimaryHDU(None,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		
		image_hdu_a1100_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1100'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1100'].wcs.to_header())
		image_hdu_a1100_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1100_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1100_I_unsmooth.header['EXTNAME'] = ('A1100_I','extension name')
		image_hdu_a1100_I_unsmooth.header['WAVELNTH'] = (1100.0,'[micrometer] wavelength')
		image_hdu_a1100_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1100_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a1400_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a1400'][:,:]*fudge_factor,header=self.unsmoothed_maps['a1400'].wcs.to_header())
		image_hdu_a1400_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a1400_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a1400_I_unsmooth.header['EXTNAME'] = ('A1400_I','extension name')
		image_hdu_a1400_I_unsmooth.header['WAVELNTH'] = (1400.0,'[micrometer] wavelength')
		image_hdu_a1400_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a1400_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		image_hdu_a2000_I_unsmooth = fits.ImageHDU(self.unsmoothed_maps['a2000'][:,:]*fudge_factor,header=self.unsmoothed_maps['a2000'].wcs.to_header())
		image_hdu_a2000_I_unsmooth.header['MJDREF'] = (0.,'[d] MJD of fiducial time')
		image_hdu_a2000_I_unsmooth.header['RADESYS'] = ('ICRS','Equatorial coordinate system')
		image_hdu_a2000_I_unsmooth.header['EXTNAME'] = ('A2000_I','extension name')
		image_hdu_a2000_I_unsmooth.header['WAVELNTH'] = (2000.0,'[micrometer] wavelength')
		image_hdu_a2000_I_unsmooth.header['STOKES'] = ('I','Stokes Parameter')
		image_hdu_a2000_I_unsmooth.header['SIGUNIT'] = ('MJy/sr','Map units')

		self.hdul_save_unsmooth = fits.HDUList([primary_hdu_unsmooth, image_hdu_a1100_I_unsmooth,image_hdu_a1400_I_unsmooth,image_hdu_a2000_I_unsmooth])
	def make_simulation_input(self,simuIDnum,path4files=''):
		if not(hasattr(self,'map_wcs')):
			self.generate_wcs()
		if not(hasattr(self,'CMB_powerspec_cls')):
			self.generate_CMB_powerspec()
		if not(hasattr(self,'CMB_map')):
			self.generate_CMB_map()
		if not(hasattr(self,'input_maps')):
			self.generate_simu_input_maps()
		if not(hasattr(self,'hdul_save')):
			self.make_simu_fits()
		tmppath = path4files+'simu'+simuIDnum+'_CMB'
		if not os.path.isdir(tmppath):
			os.mkdir(tmppath)

		self.hdul_save.writeto(tmppath+'/simu'+simuIDnum+'_CMB_map.fits',overwrite=True)
		self.hdul_save_unsmooth.writeto(tmppath+'/simu'+simuIDnum+'_CMB_map_umsmoothed.fits',overwrite=True)

		np.savetxt(tmppath+'/simu'+simuIDnum+'_CMB_powerspec.csv',self.CMB_powerspec_cls)

		f = open(tmppath+'/simu'+simuIDnum+'_CMB_info.txt', 'w')
		L = ['simuID '+simuIDnum+'\n', 'Map Size (deg) '+str(self.map_size)+'\n','Pix Size (deg) '+str(self.pix_size)+'\n','Map Center '+str(self.map_center)+'\n','WCS System '+self.wcs_system+'\n']

		f.writelines(L)
		if self.random_seed is not None:
			f.write('Random Seed '+self.random_seed)
		else:
			f.write('Random Seed None')
		f.close()


class Fraunhofer_Beamfit:
	def __init__(self,path2file,wavelength,mask_radius=2./60.,padpixels = None,inputfitsfileformat='citlali'):
		#load in the map
		if inputfitsfileformat=='citlali':
			tmpmapload = make_enmap_from_citlali_fits(path2file)
		elif inputfitsfileformat=='minkasi':
			tmpmapload = enmaps_from_fits(path2file, full_out = False, print_primary = False)
		else:
			tmpmapload = enmap.read_map(path2file)
		if padpixels is not None:
			tmpmapload = enmap.pad(tmpmapload,padpixels)
		self.original_map = tmpmapload
		self.map_mask = make_mask_enmap(self.original_map,mask_radius,centervals = [0,0],apod_width = None)

		#calculate a proxy for the rms and store that 
		maskinner = make_mask_enmap(self.original_map,1./60.,centervals = [0,0],apod_width = None)
		noisering = self.original_map*self.map_mask*maskinner
		self.noise_value = np.sqrt(np.mean(noisering**2))
		self.wavelength = wavelength

	def truncate_map(self,desired_map_size):
		masked_map = self.original_map*self.map_mask
		brightestpix = np.where(masked_map==np.amax(masked_map))
		self.peak_pixel = np.amax(masked_map)
		brightestpixpos = enmap.pix2sky(masked_map.shape, masked_map.wcs, [brightestpix[0][0],brightestpix[1][0]])
		#print(np.rad2deg(brightestpixpos)*3600.)
		
		N = int(desired_map_size/abs(masked_map.wcs.wcs.cdelt[0]))
		self.N = N
		
		newmap = np.zeros([N,N])
		newmap[:,:] = masked_map[int(brightestpix[0][0]-(N/2)):int(brightestpix[0][0]+(N/2)),int(brightestpix[1][0]-(N/2)):int(brightestpix[1][0]+(N/2))]
		
		pixellwcs = wcsutils.build((brightestpixpos[0],brightestpixpos[1]), res=masked_map.wcs.wcs.cdelt[0], shape=newmap.shape, system='tan')
		self.newmapwcs = pixellwcs
		self.trunc_map = np.roll(np.roll(enmap.enmap(newmap,wcs=pixellwcs),1),1,axis=0) #enmap.enmap(newmap,wcs=pixellwcs),1)
		
		#plot_enmap(self.trunc_map)

	def set_LMT_aperture(self,include_legs=False,plot_aperture=False):
		wavelength = self.wavelength
		delta_x = abs(wavelength/np.deg2rad(self.trunc_map.wcs.wcs.cdelt[1]*self.trunc_map.shape[1]))
		self.delta_x = delta_x
		print('The Pixel Size in the Aperture Plane is ',delta_x, ' meters')
		L = self.N*delta_x
		diam_primary = 50. ## the diameter of the primary in meters
		diam_secondary = 2.5 # diameter of the secondary in meters
		legwidths = 0.5#0.125 # quadrupod leg width in meters
		quadrupod_diam = 31. # diameter of circle defined by secondary suport
		###  make the coordinate grid
		x,y,r,phi = make_coordinate_grids(self.N,L)
		self.x = x
		self.y = y
		self.r = r
		self.phi = phi
		#figure out the legs better
		xbins = x[0,:]
		ybins = y[:,0]
		self.xbins = xbins
		self.ybins = ybins
		origx1 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origy1 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origx2 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		origy2 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		theta_rot = np.deg2rad(45.)
		
		rotx1 = (np.cos(theta_rot)*origx1)-(np.sin(theta_rot)*origy1)
		roty1 = (np.sin(theta_rot)*origx1)+(np.cos(theta_rot)*origy1)
		
		rotx1_digitize = np.digitize(rotx1, xbins)
		roty1_digitize = np.digitize(roty1, ybins)
		
		rotx2 = (np.cos(theta_rot)*origx2)-(np.sin(theta_rot)*origy2)
		roty2 = (np.sin(theta_rot)*origx2)+(np.cos(theta_rot)*origy2)
		
		rotx2_digitize = np.digitize(rotx2, xbins)
		roty2_digitize = np.digitize(roty2, ybins)
		
		## make the aperature fields THIS IS COMMON FOR ALL WAVELENGTHS
		
		A = np.ones([self.N,self.N])
		A[np.where(r>diam_primary/2)] = 0
		A[np.where(r<diam_secondary/2.)] = 0

		if include_legs:
			A[roty1_digitize,rotx1_digitize] = 0
			A[roty2_digitize,rotx2_digitize] = 0

		self.Aperture = A
		self.L = L
		
		#A[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))] = 0
		#A[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))] = 0
		
		## plot the aperature fields
		if plot_aperture:
			plt.figure()
			plt.imshow(A,extent=([-L/2, L/2, -L/2, L/2]))
			plt.title("Aperature field pattern")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()

	def set_phase(self,numberofzernrows,c=None,plot_phase=False):
		self.number_of_zernike_rows = numberofzernrows
		cart = RZern(numberofzernrows)
		self.cart = cart
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)

		if c is None:
			c = np.zeros(cart.nk)
		c[0] = 0
		lzern = 50.
		
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
		
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
		
		Phi = cart.eval_grid(c, matrix=True)
		
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
		self.phase = phase
		#phase *= A
		
		if plot_phase:
			plt.figure()
			plt.imshow(phase,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
			plt.title("Phase")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()

	def set_illumination(self):
		sig0 = 48./(2*np.sqrt(2*np.log(2)))
		edge_taper = np.ones([self.N,self.N])
		edge_taper[np.where(self.r>48./2)]=0
		illumination = gaussian(self.r,sig0)*edge_taper
		self.illumination = illumination

	def make_psf(self):
		A_complex = self.Aperture*self.illumination*np.exp(self.phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		self.PSF = enmap.enmap(PSF/np.amax(PSF),wcs=self.newmapwcs)

	def function2minimize(self,x):
		cart = RZern(self.number_of_zernike_rows)
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)
		c = x
		c[0] = 0.#x[0]
		# c[1] = 0.
		# c[2] = 0.
		# c[3] = 0.
		lzern = 50.
		
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
		
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
		
		Phi = cart.eval_grid(c, matrix=True)
		
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
			
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
	
		A_complex = self.Aperture*self.illumination*np.exp(phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		model = (PSF/np.amax(PSF))*np.amax(self.trunc_map)
		#model2 = np.roll(np.roll(model,int(x[10]),axis=0),int(x[11]))
		#model2 = np.roll(np.roll(model,1,axis=0),1)
	
		resids = self.trunc_map-model
		chisqu = np.sqrt(np.mean(resids*resids))
		return chisqu

	def fit_beam(self,c_guess=None,boundvals = None):
		if c_guess is None:
			x0 = np.zeros(self.cart.nk)
			x0[0] = 1.#np.amax(self.trunc_map)
		else:
			x0 = c_guess

		# if boundvals is None:
		# 	boundslist = []
		# 	amp_bounds = (0.95*np.amax(self.trunc_map),1.05*np.amax(self.trunc_map))
		# 	boundslist.append(amp_bounds)
		# 	for i in range(x0.size):
		# 		if i==0:
		# 			continue
		# 		boundslist.append((-2,2))

		results = minimize(self.function2minimize,x0,bounds=boundvals)
		if results.success:
			print('The fit was successful')
		else:
			print('The fit was not successful, you may need to run again with different guess or bounds')
		self.zern_coefficients = results.x
		self.zern_coefficients[0] = 0 # brute force to fix amplitude fit part
		self.set_phase(self.number_of_zernike_rows,c=results.x,plot_phase=False)

	def plot_phase(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,noshow=False):
		plt.figure()
		plt.imshow(self.phase,vmin=plot_vmin,vmax=plot_vmax,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
		plt.colorbar()

		plt.title("Phase")
		plt.xlabel("x [m]")
		plt.ylabel("y [m]")

		plt.xlim(-30,30)
		plt.ylim(-30,30)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		if noshow:
			plt.close()
		else:
			plt.show()

	def plot_surface_error(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,noshow=False):
		self.surface_error = 1E6*self.wavelength*self.phase/(4*np.pi)
		plt.figure()
		plt.imshow(1E6*self.wavelength*self.phase/(4*np.pi),vmin=plot_vmin,vmax=plot_vmax,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
		cbar = plt.colorbar()
		cbar.set_label(label='microns',rotation=270,labelpad=15,fontsize=14)

		plt.title("Surface Error")
		plt.xlabel("x [m]")
		plt.ylabel("y [m]")

		plt.xlim(-30,30)
		plt.ylim(-30,30)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')

		if noshow:
			plt.close()
		else:
			plt.show()

	def plot_results(self,plot_vmin=None,plot_vmax=None,resids_vmin=None,resids_vmax=None,save_fig_name=None,noshow=False):
		corners_tmp = np.rad2deg(enmap.corners(self.trunc_map.shape,self.trunc_map.wcs))
		imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
		fig=plt.figure(figsize=(15,12))
		plt.subplot(1,3,1)
		im = plt.imshow(self.trunc_map,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.xticks(fontsize=10)
		plt.yticks(fontsize=10)
		plt.title('Data')
		tmpmap2 = self.PSF*self.peak_pixel
		
		plt.subplot(1,3,2)
		plt.imshow(tmpmap2,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.yticks([])
		plt.title('Model')
		plt.subplot(1,3,3)
		im2 = plt.imshow(self.trunc_map-tmpmap2,extent=imextent_tmp,origin='lower',vmin=resids_vmin,vmax=resids_vmax)
		plt.yticks([])
		plt.title('Residual')
		
		cbar_ax = fig.add_axes([0.63, 0.35, 0.01, 0.3])#fig.add_axes([0.91, 0.35, 0.01, 0.3])
		cbar = fig.colorbar(im, cax=cbar_ax)
		#cbar.set_label(rotation=270,labelpad=15,fontsize=14)
		
		cbar_ax = fig.add_axes([0.91, 0.35, 0.01, 0.3])
		cbar = fig.colorbar(im2, cax=cbar_ax)
		cbar.set_label(label='mJy/beam',rotation=270,labelpad=15,fontsize=14)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')

		if noshow:
			plt.close()
		else:
			plt.show()



######################################

class FranhoferImages:
	def __init__(self,wavelength,pixelsize,imagesize):
		self.wavelength = wavelength
		if abs(wavelength-2.0E-3)<1E-6:
			self.arrayname = 'a2000'
		elif abs(wavelength-1.4E-3)<1E-6:
			self.arrayname = 'a1400'
		elif abs(wavelength-1.1E-3)<1E-6:
			self.arrayname = 'a1100'
		self.pixelsize = pixelsize
		self.N = int(imagesize/pixelsize)
		
		self.delta_x = wavelength/np.deg2rad(pixelsize*self.N)
		
		self.newmapwcs = wcsutils.build((0,0), res=pixelsize, shape=[self.N,self.N], system='tan')
		
	def set_LMT_aperture(self,include_legs=False,plot_aperture=False,xlims=None,ylims=None):
		wavelength = self.wavelength
		delta_x = self.delta_x
		print('The Pixel Size in the Aperture Plane is ',delta_x, ' meters')
		L = self.N*delta_x
		diam_primary = 50. ## the diameter of the primary in meters
		diam_secondary = 2.5 # diameter of the secondary in meters
		legwidths = 0.25#0.125 # quadrupod leg width in meters
		quadrupod_diam = 31. # diameter of circle defined by secondary suport
		###  make the coordinate grid
		x,y,r,phi = make_coordinate_grids(self.N,L)
		self.x = x
		self.y = y
		self.r = r
		self.phi = phi
		#figure out the legs better
		xbins = x[0,:]
		ybins = y[:,0]
		self.xbins = xbins
		self.ybins = ybins
		origx1 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origy1 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origx2 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		origy2 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		theta_rot = np.deg2rad(45.)

		rotx1 = (np.cos(theta_rot)*origx1)-(np.sin(theta_rot)*origy1)
		roty1 = (np.sin(theta_rot)*origx1)+(np.cos(theta_rot)*origy1)

		rotx1_digitize = np.digitize(rotx1, xbins)
		roty1_digitize = np.digitize(roty1, ybins)

		rotx2 = (np.cos(theta_rot)*origx2)-(np.sin(theta_rot)*origy2)
		roty2 = (np.sin(theta_rot)*origx2)+(np.cos(theta_rot)*origy2)

		rotx2_digitize = np.digitize(rotx2, xbins)
		roty2_digitize = np.digitize(roty2, ybins)

		## make the aperature fields THIS IS COMMON FOR ALL WAVELENGTHS

		A = np.ones([self.N,self.N])
		A[np.where(r>diam_primary/2)] = 0
		A[np.where(r<diam_secondary/2.)] = 0

		if include_legs:
			A[roty1_digitize,rotx1_digitize] = 0
			A[roty2_digitize,rotx2_digitize] = 0

		self.Aperture = A
		self.L = L

		#A[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))] = 0
		#A[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))] = 0

		## plot the aperature fields
		if plot_aperture:
			plt.figure()
			plt.imshow(A,extent=([-L/2, L/2, -L/2, L/2]))
			if xlims is not None:
				plt.xlim(xlims)
			if ylims is not None:
				plt.ylim(ylims)
			plt.title("Aperature field pattern")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()
			
	def set_phase(self,numberofzernrows,c=None,plot_phase=False,xlims=None,ylims=None,save_fig_name=None):
		self.number_of_zernike_rows = numberofzernrows
		cart = RZern(numberofzernrows)
		self.cart = cart
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)

		if c is None:
			c = np.zeros(cart.nk)
		lzern = 50.
		self.zern_coefficients = c

		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))

		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)

		Phi = cart.eval_grid(c, matrix=True)

		Phi[np.where(np.isnan(Phi)==True)] = 0.0
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
		self.phase = phase
		#phase *= A

		if plot_phase:
			plt.figure()
			plt.imshow(phase,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
			if xlims is not None:
				plt.xlim(xlims)
			if ylims is not None:
				plt.ylim(ylims)
			plt.title("Phase")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			if save_fig_name is not None:
				plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
			plt.show()
	def set_illumination(self,aperture_fwhm = 48.,edge_taper_diameter=48.,plot_illumination=False,xlims=None,ylims=None):
		sig0 = aperture_fwhm/(2*np.sqrt(2*np.log(2)))
		edge_taper = np.ones([self.N,self.N])
		edge_taper[np.where(self.r>edge_taper_diameter/2)]=0
		illumination = gaussian(self.r,sig0)*edge_taper
		self.illumination = illumination
		if plot_illumination:
			plt.figure()
			plt.imshow(illumination,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
			if xlims is not None:
				plt.xlim(xlims)
			if ylims is not None:
				plt.ylim(ylims)
			plt.title("Illumination")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()
		
	def make_psf(self):
		A_complex = self.Aperture*self.illumination*np.exp(self.phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		self.PSF = enmap.enmap(PSF/np.amax(PSF),wcs=self.newmapwcs)

	def plot_psf(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,xlims=None,ylims=None,plotdB=False,plot_title=None,cbar_label=None):
		corners_tmp = np.rad2deg(enmap.corners(self.PSF.shape,self.PSF.wcs))
		imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
		fig=plt.figure()
		if plotdB:
			im = plt.imshow(10.*np.log10(self.PSF),extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		else:
			im = plt.imshow(self.PSF,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.xticks(fontsize=10)
		plt.yticks(fontsize=10)
		if xlims is not None:
			plt.xlim(xlims)
		if ylims is not None:
			plt.ylim(ylims)
		if plot_title is None:
			plt.title('PSF')
		else:
			plt.title(plot_title)
		cbar = plt.colorbar()
		if cbar_label is not None:
			cbar.set_label(cbar_label,rotation=-90,fontsize=14)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		plt.show()
		
	def make_citlali_map(self,sourcename,sourceflux,noiselevel,rootpath=''):
		noisemap = noiselevel*enmap.rand_gauss(self.PSF.shape,self.PSF.wcs)
		self.noisemap = noisemap
		outputmap = noisemap+(sourceflux*self.PSF)
		self.outputmap = outputmap
		
		enmap.write_fits(rootpath+'/beamsimu_'+sourcename+'_'+self.arrayname+'_map.fits', outputmap)
			
		np.savetxt(rootpath+'/beamsimu_'+sourcename+'_'+self.arrayname+'_zerncoefficients.csv',self.zern_coefficients,delimiter=',')
		np.savetxt(rootpath+'/beamsimu_'+sourcename+'_'+self.arrayname+'_noiselevel.csv',np.array([noiselevel]),delimiter=',')


class Fraunhofer_Beamfit_v2:
	def __init__(self,paths2file,wavelength,mask_radius=2./60.,map_center = [0.,0.],padpixels = None,inputfitsfileformat='citlali'):
		
		# this class fits one wavelength at a time
			
		self.wavelength = wavelength
		self.wavelength_meters = wavelength*1E-3
		
		self.surface_error = {}
		
		#load in the map
		
		if inputfitsfileformat=='citlali':
			tmpmapload = make_enmap_from_citlali_fits(paths2file)  
		elif inputfitsfileformat=='minkasi':
			tmpmapload = enmaps_from_fits(paths2file)
		else:
			tmpmapload = enmap.read_map(paths2file)
		if padpixels is not None:
			tmpmapload = enmap.pad(tmpmapload,padpixels)

		if tmpmapload.wcs.wcs.ctype[0]=='AZOFFSET':
			tmpmapload.wcs.wcs.ctype[0] = 'RA---TAN'
			tmpmapload.wcs.wcs.cdelt[0] = tmpmapload.wcs.wcs.cdelt[0]/3600.
			tmpmapload.wcs.wcs.cunit[0] = 'deg'
		if tmpmapload.wcs.wcs.ctype[1]=='ELOFFSET':
			tmpmapload.wcs.wcs.ctype[1] = 'DEC--TAN'
			tmpmapload.wcs.wcs.cdelt[1] = tmpmapload.wcs.wcs.cdelt[1]/3600.
			tmpmapload.wcs.wcs.cunit[1] = 'deg'

		
		self.original_map = tmpmapload

		
		self.map_center = SkyCoord(ra=map_center[0]*u.deg,dec=map_center[1]*u.deg)
		map_mask_tmp= make_mask_enmap(tmpmapload,mask_radius,centervals = map_center,apod_width = None)
		self.map_mask = map_mask_tmp
		
		
		maskinner = make_mask_enmap(tmpmapload,1./60.,centervals = map_center,apod_width = None)
		noisering = tmpmapload*(map_mask_tmp-maskinner)
		noise_values_tmp = np.sqrt(np.mean(noisering**2))
		self.noise_values = noise_values_tmp

	def truncate_map(self,desired_deltax_size,center_on_brightest_pix=True):
		self.newmapwcs = {}
		self.trunc_map = {}
		self.peak_pixel = {}
		self.N = {}
		#mapsize = int(wavelength/(np.deg2rad(self.trunc_map.wcs.wcs.cdelt[1])*desired_deltax_size))
		
		masked_map = self.original_map*self.map_mask
		brightestpix = np.where(masked_map==np.amax(masked_map))
		self.peak_pixel = np.amax(masked_map)
		N_tmp = int(self.wavelength_meters/(np.deg2rad(abs(self.original_map.wcs.wcs.cdelt[1]))*desired_deltax_size))
		self.N = N_tmp
		if center_on_brightest_pix:
			tmpcoords = enmap.pix2sky(masked_map.shape, masked_map.wcs, brightestpix)
			center_skycoord = SkyCoord(ra=tmpcoords[1]*u.rad,dec=tmpcoords[0]*u.rad)
		else:
			center_skycoord = self.map_center
		tmp = Cutout2D(masked_map, center_skycoord, [N_tmp,N_tmp], wcs=masked_map.wcs)
		self.newmapwcs = tmp.wcs
		self.trunc_map = tmp.data

	def set_LMT_aperture(self,include_legs=False,plot_aperture=False):
		
		wavelength = self.wavelength_meters
		delta_x = abs(wavelength/np.deg2rad(self.trunc_map.wcs.wcs.cdelt[1]*self.trunc_map.shape[1]))
		self.delta_x = delta_x
		#print('The Pixel Size in the Aperture Plane is ',delta_x, ' meters')
		L = self.N*delta_x
		diam_primary = 50. ## the diameter of the primary in meters
		diam_secondary = 2.5 # diameter of the secondary in meters
		legwidths = 0.5#0.125 # quadrupod leg width in meters
		quadrupod_diam = 31. # diameter of circle defined by secondary suport
		###  make the coordinate grid
		x,y,r,phi = make_coordinate_grids(self.N,L)
		self.x = x
		self.y = y
		self.r = r
		self.phi = phi
		#figure out the legs better
		xbins = x[0,:]
		ybins = y[:,0]
		self.xbins = xbins
		self.ybins = ybins
		origx1 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origy1 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(x)<legwidths))]
		origx2 = x[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		origy2 = y[np.where(np.logical_and(r<quadrupod_diam/2.,np.abs(y)<legwidths))]
		theta_rot = np.deg2rad(45.)
		
		rotx1 = (np.cos(theta_rot)*origx1)-(np.sin(theta_rot)*origy1)
		roty1 = (np.sin(theta_rot)*origx1)+(np.cos(theta_rot)*origy1)
		
		rotx1_digitize = np.digitize(rotx1, xbins)
		roty1_digitize = np.digitize(roty1, ybins)
		
		rotx2 = (np.cos(theta_rot)*origx2)-(np.sin(theta_rot)*origy2)
		roty2 = (np.sin(theta_rot)*origx2)+(np.cos(theta_rot)*origy2)
		
		rotx2_digitize = np.digitize(rotx2, xbins)
		roty2_digitize = np.digitize(roty2, ybins)
		
		## make the aperature fields THIS IS COMMON FOR ALL WAVELENGTHS
		
		A = np.ones([self.N,self.N])
		A[np.where(r>diam_primary/2)] = 0
		A[np.where(r<diam_secondary/2.)] = 0
		
		if include_legs:
			A[roty1_digitize,rotx1_digitize] = 0
			A[roty2_digitize,rotx2_digitize] = 0
		
		self.Aperture = A
		self.L = L
		
		## plot the aperature fields
		if plot_aperture:
			plt.figure()
			plt.imshow(A,extent=([-L/2, L/2, -L/2, L/2]))
			plt.title("Aperature field pattern")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()
	
	def set_phase(self,numberofzernrows,c=None,plot_phase=False):
		self.number_of_zernike_rows = numberofzernrows
		cart = RZern(numberofzernrows)
		self.cart = cart
		
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)
		
		if c is None:
			c = np.zeros(cart.nk)
		c[0] = 0
		lzern = 50.
		
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
		
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
		
		Phi = cart.eval_grid(c, matrix=True)
		
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
		self.phase = phase
		#phase *= A
		
		if plot_phase:
			plt.figure()
			plt.imshow(self.phase,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
			plt.title("Phase")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()

	def set_illumination(self,aperture_fwhm = 48.,edge_taper_diameter=48.,plot_illumination=False):

		sig0 = aperture_fwhm/(2*np.sqrt(2*np.log(2)))
		edge_taper = np.ones([self.N,self.N])
		edge_taper[np.where(self.r>edge_taper_diameter/2.)]=0
		illumination = gaussian(self.r,sig0)*edge_taper
		self.illumination = illumination
		if plot_illumination:
			plt.figure()
			plt.imshow(self.illumination,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
			plt.title("illumination")
			plt.xlabel("x [m]")
			plt.ylabel("y [m]")
			plt.colorbar()
			plt.show()


	def make_psf(self):
		A_complex = self.Aperture*self.illumination*np.exp(self.phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength_meters,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		self.PSF = enmap.enmap(PSF/np.amax(PSF),wcs=self.newmapwcs)
	
	def function2minimize(self,x):
		cart = RZern(self.number_of_zernike_rows)
			
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)

		xoff = 0#int(x[0])
		yoff = 0#int(x[1])
		theta = 0.#x[0]

		c = x[1:]#x[1:]
		c[0] = 0.#x[0]
		lzern = 50.
	
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
	
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
	
		Phi = cart.eval_grid(c, matrix=True)
	
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
	
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
	
		A_complex = self.Aperture*self.illumination*np.exp(phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength_meters,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		model_raw = enmap.enmap(x[0]*(PSF/np.amax(PSF)),wcs=self.newmapwcs) #enmap.enmap(np.amax(self.trunc_map)*(PSF/np.amax(PSF)),wcs=self.newmapwcs)
	
		# Now translate the model
		model_rotate = enmap.enmap(rotate(model_raw,theta,reshape=False),wcs=model_raw.wcs)
		model_translated = enmap.shift(model_rotate,[xoff,yoff],keepwcs=True)
	
		resids = self.trunc_map-model_translated
		chisquare = np.sqrt(np.mean(resids*resids))
		self.cost = np.sum(chisquare)
		self.fit_step_counter+=1
		if self.fit_step_counter%500==0:
			print('On fit step ',self.fit_step_counter,' with cost ',np.sum(chisquare))
		return chisquare
		
	def fit_beam(self,c_guess=None,boundvals = None):
		x0 = np.zeros((self.cart.nk)+1) # need to make an array that has the zernike coeffs plus 1 for theta0
		x0[0] = np.amax(self.trunc_map)
		
		if c_guess is not None:
			x0[1:] = c_guess
		
		self.fit_step_counter = 0
		results = minimize(self.function2minimize,x0,bounds=boundvals)
		self.results = results
		if results.success:
			print('The fit was successful. Cost =', self.cost)
		else:
			print('The fit was not successful, you may need to run again with different guess or bounds. Cost =', self.cost)
		self.zern_coefficients = results.x[1:]#results.x[1:]
		self.zern_coefficients[0] = 0 # brute force to fix amplitude fit part
		self.set_phase(self.number_of_zernike_rows,c=self.zern_coefficients,plot_phase=False)
		
		A_complex = self.Aperture*self.illumination*np.exp(self.phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength_meters,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		tmppsf_raw = enmap.enmap(results.x[0]*(PSF/np.amax(PSF)),wcs=self.newmapwcs)#enmap.enmap(np.amax(self.trunc_map)*(PSF/np.amax(PSF)),wcs=self.newmapwcs)

		theta = 0.#results.x[0]
		xoff = 0 #results.x[0]
		yoff = 0 #results.x[1]
		
		tmp_rotate = enmap.enmap(rotate(tmppsf_raw,theta,reshape=False),wcs=tmppsf_raw.wcs)
		tmp_translated = enmap.shift(tmp_rotate,[xoff,yoff],keepwcs=True)
		self.bestfitbeam = tmp_translated

	def plot_phase(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,noshow=False):
		plt.figure()
		plt.imshow(self.phase,vmin=plot_vmin,vmax=plot_vmax,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
		plt.colorbar()
		
		plt.title("Phase")
		plt.xlabel("x [m]")
		plt.ylabel("y [m]")
		
		plt.xlim(-30,30)
		plt.ylim(-30,30)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		if noshow:
			plt.close()
		else:
			plt.show()

	def plot_surface_error(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,noshow=False):

		tmpwavelength = self.wavelength_meters
		
		self.surface_error = 1E6*tmpwavelength*self.phase/(4*np.pi)
		plt.figure()
		plt.imshow(self.surface_error,vmin=plot_vmin,vmax=plot_vmax,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
		cbar = plt.colorbar()
		cbar.set_label(label='microns',rotation=270,labelpad=15,fontsize=14)
		
		plt.title("Surface Error")
		plt.xlabel("x [m]")
		plt.ylabel("y [m]")
		
		plt.xlim(-30,30)
		plt.ylim(-30,30)
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		
		if noshow:
			plt.close()
		else:
			plt.show()

	def plot_results(self,plot_vmin=None,plot_vmax=None,resids_vmin=None,resids_vmax=None,save_fig_name=None,noshow=False,xlims=None,ylims=None):
		
		corners_tmp = np.rad2deg(enmap.corners(self.trunc_map.shape,self.trunc_map.wcs))
		imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
		fig=plt.figure(figsize=(15,4))
		plt.subplot(1,3,1)
		im = plt.imshow(self.trunc_map,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.xticks(fontsize=10)
		plt.yticks(fontsize=10)
		if xlims is not None:
			plt.xlim(xlims)
		if ylims is not None:
			plt.ylim(ylims)
		plt.title('Data')
		tmpmap2 = self.bestfitbeam
		
		plt.subplot(1,3,2)
		plt.imshow(tmpmap2,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.yticks([])
		if xlims is not None:
			plt.xlim(xlims)
		if ylims is not None:
			plt.ylim(ylims)
		plt.title('Model')
		plt.subplot(1,3,3)
		im2 = plt.imshow(self.trunc_map-tmpmap2,extent=imextent_tmp,origin='lower',vmin=resids_vmin,vmax=resids_vmax)
		plt.yticks([])
		if xlims is not None:
			plt.xlim(xlims)
		if ylims is not None:
			plt.ylim(ylims)
		plt.title('Residual')
		
		plt.suptitle(str(self.wavelength)+' mm ')
		
		cbar_ax = fig.add_axes([0.62, 0.1, 0.01, 0.8])#fig.add_axes([0.91, 0.35, 0.01, 0.3])
		cbar = fig.colorbar(im, cax=cbar_ax)
		#cbar.set_label(rotation=270,labelpad=15,fontsize=14)
		
		cbar_ax = fig.add_axes([0.895, 0.1, 0.01, 0.8])
		cbar = fig.colorbar(im2, cax=cbar_ax)
		cbar.set_label(label='mJy/beam',rotation=270,labelpad=15,fontsize=14)
		
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		
		if noshow:
			plt.close()
		else:
			plt.show()

	def plot_mod_phase(self,zern_inds_to_include):
		cart = RZern(self.number_of_zernike_rows)
		self.cart = cart
		
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)
		
		ctmp = np.zeros(self.zern_coefficients.size)
		ctmp[zern_inds_to_include] = self.zern_coefficients[zern_inds_to_include]


		lzern = 50.
		
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
		
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
		
		Phi = cart.eval_grid(ctmp, matrix=True)
		
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
		#self.phase = phase
		#phase *= A
		

		plt.figure()
		plt.imshow(phase,extent=([-self.L/2, self.L/2, -self.L/2, self.L/2]))
		plt.title("Phase")
		plt.xlabel("x [m]")
		plt.ylabel("y [m]")
		plt.xlim(-30,30)
		plt.ylim(-30,30)
		plt.colorbar()
		plt.show()
	def plot_psf(self,plot_vmin=None,plot_vmax=None,save_fig_name=None,xlims=None,ylims=None):
		corners_tmp = np.rad2deg(enmap.corners(self.PSF.shape,self.PSF.wcs))
		imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
		fig=plt.figure()
		im = plt.imshow(self.PSF*np.amax(self.trunc_map),extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
		plt.xticks(fontsize=10)
		plt.yticks(fontsize=10)
		if xlims is not None:
			plt.xlim(xlims)
		if ylims is not None:
			plt.ylim(ylims)
		plt.title('PSF')
		plt.colorbar()
		if save_fig_name is not None:
			plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
		plt.show()



	#emcee stuff
	def function2minimize_mcmc(self,x):
		cart = RZern(self.number_of_zernike_rows)
			
		n1, n2 = self.x.shape[0], self.x.shape[1]
		ddx = np.linspace(-1.0, 1.0, n1)
		ddy = np.linspace(-1.0, 1.0, n2)
		xv, yv = np.meshgrid(ddx, ddy)
		cart.make_cart_grid(xv, yv)

		xoff = 0#int(x[0])
		yoff = 0#int(x[1])
		theta = 0.#x[0]
		c = np.empty(x[1:].size+1)
		c[1:] = x[1:]#x[1:]
		c[0] = 0.#x[0]
		lzern = 50.
	
		xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
	
		xzerndigit = np.digitize(xzern,self.xbins)
		yzerndigit = np.digitize(yzern,self.ybins)
	
		Phi = cart.eval_grid(c, matrix=True)
	
		Phi[np.where(np.isnan(Phi)==True)] = 0.0
	
		phase = np.zeros(self.Aperture.shape)
		phase[yzerndigit,xzerndigit] = Phi
	
		A_complex = self.Aperture*self.illumination*np.exp(phase*1j)
		angular_width,U = Fraunhofer(A_complex,self.wavelength_meters,self.delta_x)
		PSF,PSF_dB = Convert_field_to_PSF(U)
		model_raw = enmap.enmap(x[0]*(PSF/np.amax(PSF)),wcs=self.newmapwcs) #enmap.enmap(np.amax(self.trunc_map)*(PSF/np.amax(PSF)),wcs=self.newmapwcs)
	
		# Now translate the model
		model_rotate = enmap.enmap(rotate(model_raw,theta,reshape=False),wcs=model_raw.wcs)
		model_translated = enmap.shift(model_rotate,[xoff,yoff],keepwcs=True)
	
		resids = self.trunc_map-model_translated
		chisquare = np.sqrt(np.mean(resids*resids))
		self.cost = np.sum(chisquare)
		
		return chisquare

	def log_prior(self, params, boundvals):
		"""
		Uniform prior: returns 0 if all parameters are within the provided bounds,
		else returns -np.inf.
		boundvals should be an iterable of (min, max) pairs for each parameter.
		"""
		for p, (lower, upper) in zip(params, boundvals):
			if not (lower <= p <= upper):
				return -np.inf
		return 0.0

	def log_likelihood(self, params):
		chi2 = self.function2minimize_mcmc(params)
		#print(chi2)
		if not np.isfinite(chi2):
			return -np.inf
		return -0.5 * chi2

	def log_probability(self, params, boundvals):
		"""
		Combines the log prior and log likelihood.
		"""
		lp = self.log_prior(params, boundvals)

		if not np.isfinite(lp):
			#print('not finite')
			return -np.inf
		return lp + self.log_likelihood(params)

	def fit_beam_mcmc(self, c_guess=None, boundvals=None, n_walkers=32, n_steps=5000, burn_in=1000):
		"""
		Perform an MCMC fit to sample the posterior distribution of the beam model parameters.
		
		Parameters:
		  c_guess   : Initial guess for the parameters. If None, you might use the result of your chi-squared fit.
		  boundvals : Bounds for the parameters as an iterable of (min, max) pairs.
		  n_walkers : Number of walkers for the ensemble sampler.
		  n_steps   : Total number of MCMC steps.
		  burn_in   : Number of steps to discard as burn-in.
		
		Returns:
		  samples   : Flattened chain of samples after burn-in.
		"""
		if c_guess is None:
			raise ValueError("An initial guess (c_guess) must be provided.")
		if boundvals is None:
			raise ValueError("Boundaries for the parameters (boundvals) must be provided.")
			
		ndim = len(c_guess)
		# Initialize walkers in a tiny ball around the initial guess
		pos = c_guess + 1e-4 * np.random.randn(n_walkers, ndim)

		self.fit_step_counter=0

		# Set up the sampler
		sampler = emcee.EnsembleSampler(n_walkers, ndim, lambda params: self.log_probability(params, boundvals))
		print("Starting MCMC...")
		sampler.run_mcmc(pos, n_steps, progress=True)
		print("MCMC complete.")
		self.sampler = sampler

		# Discard burn-in and flatten the chain
		samples = sampler.get_chain(discard=burn_in, flat=True)

		self.mcmc_samples = samples  # Store samples for later use if desired.
		return samples

	def plot_posterior(self, samples=None, param_labels=None,noshow=True):
		if samples is None:
			if not hasattr(self, "mcmc_samples"):
				raise ValueError("No samples found. Run fit_beam_mcmc first or provide samples.")
			samples = self.mcmc_samples

		# If no labels are provided, create generic ones.
		if param_labels is None:
			param_labels = [f"p{i}" for i in range(samples.shape[1])]

		# Compute range for each parameter.
		range_list = []
		for i in range(samples.shape[1]):
			param_samples = samples[:, i]
			min_val, max_val = np.min(param_samples), np.max(param_samples)
			# If there's no dynamic range, add a small epsilon
			if np.isclose(min_val, max_val):
				epsilon = abs(min_val) * 0.1 if min_val != 0 else 1e-3
				min_val, max_val = min_val - epsilon, max_val + epsilon
			range_list.append((min_val, max_val))

		fig = corner.corner(samples, labels=param_labels, range=range_list, show_titles=True)
		if noshow:
			plt.close()
		else:
			plt.show()
		return fig
	def estimate_most_likely_params(self, samples=None, boundvals=None):
		"""
		Estimate and return the most likely parameters (MAP estimate) from the MCMC samples.

		Parameters:
		  samples   : Optional. An array of MCMC samples of shape (n_samples, n_params). 
					  If None, self.mcmc_samples is used.
		  boundvals : Required. A list of (min, max) pairs for each parameter, used to evaluate the log probability.

		Returns:
		  map_params   : The parameter set corresponding to the highest log probability.
		  map_log_prob : The log probability of that parameter set.
		"""
		if samples is None:
			if not hasattr(self, "mcmc_samples"):
				raise ValueError("No MCMC samples available. Run fit_beam_mcmc first.")
			samples = self.mcmc_samples

		if boundvals is None:
			raise ValueError("boundvals must be provided to evaluate the log probability.")

		# Evaluate the log probability for each sample
		log_probs = np.array([self.log_probability(sample, boundvals) for sample in samples])
		idx_max = np.argmax(log_probs)
		map_params = samples[idx_max]
		map_log_prob = log_probs[idx_max]
		print("Maximum a posteriori parameters:", map_params)
		print("Log probability:", map_log_prob)
		self.max_post_params = map_params
		return map_params, map_log_prob
	def estimate_covariance(self, samples=None):
		"""
		Estimate and return the covariance matrix from the MCMC samples.
		
		Parameters:
		  samples : Optional. An array of MCMC samples. If None, uses self.mcmc_samples.
		  
		Returns:
		  cov_matrix : Covariance matrix computed from the samples.
		"""
		if samples is None:
			if not hasattr(self, "mcmc_samples"):
				raise ValueError("No MCMC samples available. Run fit_beam_mcmc first.")
			samples = self.mcmc_samples
			
		# np.cov expects variables in columns; since samples is (n_samples, n_params),
		# we set rowvar=False.
		cov_matrix = np.cov(samples, rowvar=False)
		self.cov_matrix = cov_matrix
		return cov_matrix

	def check_convergence(self, burn_in=1000, thin=1):
		"""
		Check the convergence of the MCMC chains using the estimated autocorrelation time.

		This function assumes that self.sampler is set after running fit_beam_mcmc.

		Parameters:
		  burn_in : Number of steps discarded as burn-in (must match what was used in fit_beam_mcmc).
		  thin    : Thinning factor for the chain, if desired.
		  
		Returns:
		  tau        : An array of estimated autocorrelation times for each parameter.
		  converged  : Boolean flag. True if all parameters have at least 50 times more post-burn-in steps than tau.
		"""


		if not hasattr(self, "sampler"):
			raise ValueError("No sampler stored. Ensure that fit_beam_mcmc saves the sampler as self.sampler.")

		# Get the chain with shape (n_steps, n_walkers, n_params)
		try:
			tau = self.sampler.get_autocorr_time(tol=0)
			print("Estimated autocorrelation times for each parameter:", tau)
		except Exception as e:
			print("Could not estimate autocorrelation time. More steps may be needed:", e)
			return None, False

		# Total number of steps used after burn-in
		chain = self.sampler.get_chain(discard=burn_in, thin=thin, flat=False)
		n_steps = chain.shape[0]
		
		# Check if the chain length is at least 50 times the autocorrelation time
		if np.all(n_steps > 50 * tau):
			print("Chains appear to be well converged (n_steps > 50 * tau).")
			converged = True
		else:
			print("Chains may not be fully converged. Consider increasing n_steps.")
			converged = False

		return tau, converged
########
## Some Functions and classes I made to do pixel-pixel comparisons between citlali outputs and tolteca inputs
########




class citlali_maps:
	def __init__(self,fitsfilepath):
		fitsfile = fits.open(fitsfilepath)

		self.primary_header = fitsfile[0].header
		
		self.maps = {}
		self.headers = {}
		
		for i, hdu in enumerate(fitsfile):
			# Check if there is data in the HDU (it might be None for non-image extensions)
			if hdu.data is not None:
				# Try to get the extension name from the header.
				extname = hdu.header.get('EXTNAME')
				# If there's no EXTNAME, use the index as a fallback.
				key = extname if extname is not None else f"EXT_{i}"
				
				tmpimage = hdu.data[0,0,:,:]
				tmpheader = hdu.header.copy()
				del tmpheader['NAXIS3']
				del tmpheader['NAXIS4']
				del tmpheader['CTYPE3']
				del tmpheader['CUNIT3']
				del tmpheader['CRVAL3']
				del tmpheader['CDELT3']
				del tmpheader['CRPIX3']
				del tmpheader['CTYPE4']
				del tmpheader['CUNIT4']
				del tmpheader['CRVAL4']
				del tmpheader['CDELT4']
				del tmpheader['CRPIX4']
				tmpheader['NAXIS'] = 2
				tmpwcs = WCS(header=tmpheader)
				tmpenmap = enmap.enmap(tmpimage,wcs=tmpwcs)

				self.headers[key] = tmpheader
				self.maps[key] = tmpenmap
		fitsfile.close()

	def convert_signalmap_to_MJypersr(self,arrayname):
		if arrayname=='a2000':
			beamsize = 10.*u.arcsec
		elif arrayname=='a1400':
			beamsize = 6.*u.arcsec
		elif arrayname=='a1100':
			beamsize = 5.*u.arcsec
		beamsolidangle = 2*np.pi*(beamsize/2.355)**2
		convertfactor = ((1.*u.mJy/(beamsolidangle)).to(u.MJy/u.sr)).value
		self.maps['signal_I'] = self.maps['signal_I']*convertfactor

	def make_submaps(self,boxcenter,boxsize):
		self.submaps = {}
		box = np.deg2rad(np.array([[boxcenter[1]-boxsize/2.,boxcenter[0]+boxsize/2.],[boxcenter[1]+boxsize/2.,boxcenter[0]-boxsize/2.]]))
		for i in self.maps:
			self.submaps[i] = enmap.submap(self.maps[i],box)

	def project_maps(self,proj_map):
		for i in self.maps:
			self.maps[i] = enmap.project(self.maps[i],proj_map.shape,proj_map.wcs)



	def fit_2DGaussian(self,
		gauss_center_guess=np.array([0.,0.]),fwhms_guess=np.array([5./3600,5./3600.]),
		theta_guess=0., amp_guess=None,bounds=None,
		print_fit_results = False):
		if not hasattr(self, 'submaps'):
			print("submaps have not been generated. Do that first.")
			return 0
		else:
			if amp_guess is None:
				tmpampguess = np.amax(self.submaps['signal_I'])
			else:
				tmpampguess = amp_guess
			beam_params = np.array([gauss_center_guess[0],gauss_center_guess[1],fwhms_guess[0],fwhms_guess[1],theta_guess,tmpampguess])

			if bounds is None:
				bounds_center0 = (gauss_center_guess[0]-(15./3600.),gauss_center_guess[0]+(15./3600.))
				bounds_center1 = (gauss_center_guess[1]-(15./3600.),gauss_center_guess[1]+(15./3600.))
				bounds_fwhm0 = (5./3600.,12./3600.)
				bounds_fwhm1 = (5./3600.,12./3600.)
				bounds_theta0 = (-5,5)
				bounds_amp = (0.75*np.amax(self.submaps['signal_I']),1.25*np.amax(self.submaps['signal_I']))
				bounds_tot = (bounds_center0,bounds_center1,bounds_fwhm0,bounds_fwhm1,bounds_theta0,bounds_amp)
			else:
				bounds_tot = bounds

			results = minimize(beam_fit_chisquare,beam_params,args=self.submaps['signal_I'],bounds=bounds_tot)
			self.beamfit_results = results.x
			if print_fit_results:
				print_results(results)
			tmpresults = gaussian_2D(self.submaps['signal_I'],[results.x[0],results.x[1]],[results.x[2],results.x[3]],results.x[4],results.x[5])
			self.fitted_beam = tmpresults
			return results

	def fit_2DGaussian_sourcefinder(self,mapstr = 'signal_I',
		gauss_center_guess=np.array([0.,0.]),fwhms_guess=np.array([5./3600,5./3600.]),
		theta_guess=0., amp_guess=None,bounds=None,
		print_fit_results = False):
		if not hasattr(self, 'submaps'):
			print("submaps have not been generated. Do that first.")
			return 0
		else:
			if amp_guess is None:
				tmpampguess = np.amax(self.submaps[mapstr])
			else:
				tmpampguess = amp_guess
			beam_params = np.array([gauss_center_guess[0],gauss_center_guess[1],fwhms_guess[0],fwhms_guess[1],theta_guess,tmpampguess])

			if bounds is None:
				bounds_center0 = (gauss_center_guess[0]-(15./3600.),gauss_center_guess[0]+(15./3600.))
				bounds_center1 = (gauss_center_guess[1]-(15./3600.),gauss_center_guess[1]+(15./3600.))
				bounds_fwhm0 = (5./3600.,12./3600.)
				bounds_fwhm1 = (5./3600.,12./3600.)
				bounds_theta0 = (-5,5)
				bounds_amp = (0.75*np.amax(self.submaps[mapstr]),1.25*np.amax(self.submaps[mapstr]))
				bounds_tot = (bounds_center0,bounds_center1,bounds_fwhm0,bounds_fwhm1,bounds_theta0,bounds_amp)
			else:
				bounds_tot = bounds

			results = minimize(beam_fit_chisquare,beam_params,args=self.submaps[mapstr],bounds=bounds_tot)
			self.beamfit_results = results.x
			if print_fit_results:
				print_results(results)
			tmpresults = gaussian_2D(self.maps[mapstr],[results.x[0],results.x[1]],[results.x[2],results.x[3]],results.x[4],results.x[5])
			self.fitted_beam = tmpresults
			return results



	def plot_summary(self,signal_map_vmin = None,signal_map_vmax=None):


		fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(15, 10), subplot_kw={'projection': self.maps['signal_I'].wcs})


		# Flatten axes array for easy iteration
		#axes = axes.flatten()
		
		for i,name in enumerate(self.maps):
			# Set the correct WCS projection for each subplot

			ax = plt.subplot(2, 3, i + 1)


		
			# Display the image with WCS projection

			tmpvmin = self.maps[name].min()
			tmpvmax = self.maps[name].max()
			if signal_map_vmin is not None:
				tmpsignal_vmin = signal_map_vmin
			if signal_map_vmax is not None:
				tmpsignal_vmax = signal_map_vmax
			if name=='signal_I' and signal_map_vmin==None:
				tmpsignal_vmin = np.median(self.maps[name][self.maps[name]!=0.0])-(0.001*np.median(self.maps[name][self.maps[name]!=0.0]))
			if name=='signal_I' and signal_map_vmax==None:
				tmpsignal_vmax = np.median(self.maps[name][self.maps[name]!=0.0])+(500*np.median(self.maps[name][self.maps[name]!=0.0]))
			if name=='signal_I':
				tmpvmin = tmpsignal_vmin
				tmpvmax = tmpsignal_vmax
			if name=='kernel':
				tmpvmin=0
				tmpvmax=0.9
			
			img = ax.imshow(self.maps[name], origin='lower', cmap='gray', vmin=tmpvmin, vmax=tmpvmax)
			cbar = fig.colorbar(img, ax=ax, orientation="vertical", shrink=0.5)
			ax.set_title(name)
		
			# Set WCS coordinate labels
			ax.set_xlabel("RA")
			ax.set_ylabel("Dec")
		
		plt.tight_layout()
		plt.subplots_adjust(hspace=-0.3) 
		plt.show()


class citlali_maps_fg:
	def __init__(self,fitsfilepath):
		fitsfile = fits.open(fitsfilepath)

		self.primary_header = fitsfile[0].header
		
		self.maps = {}
		
		for i, hdu in enumerate(fitsfile):
			# Check if there is data in the HDU (it might be None for non-image extensions)
			if hdu.data is not None:
				# Try to get the extension name from the header.
				extname = hdu.header.get('EXTNAME')
				# If there's no EXTNAME, use the index as a fallback.
				key = extname if extname is not None else f"EXT_{i}"
				
				tmpimage = hdu.data[0,0,:,:]
				tmpheader = hdu.header.copy()
				del tmpheader['NAXIS3']
				del tmpheader['NAXIS4']
				del tmpheader['CTYPE3']
				del tmpheader['CUNIT3']
				del tmpheader['CRVAL3']
				del tmpheader['CDELT3']
				del tmpheader['CRPIX3']
				del tmpheader['CTYPE4']
				del tmpheader['CUNIT4']
				del tmpheader['CRVAL4']
				del tmpheader['CDELT4']
				del tmpheader['CRPIX4']
				tmpheader['NAXIS'] = 2
				tmpwcs = WCS(header=tmpheader)
				tmpenmap = enmap.enmap(tmpimage,wcs=tmpwcs)
				
				self.maps[key] = tmpenmap
		fitsfile.close()
		# project all the maps into the first map
		tmpfirstind = list(self.maps.keys())[0]

		for key in self.maps.keys():
			self.maps[key] = enmap.project(self.maps[key],self.maps[tmpfirstind].shape,self.maps[tmpfirstind].wcs)


		self.pol_maps = {}
		self.pol_maps['arrayframe_Q'] = self.maps['signal_fg_0_I']-self.maps['signal_fg_2_I']
		self.pol_maps['arrayframe_U'] = self.maps['signal_fg_1_I']-self.maps['signal_fg_3_I']
		self.pol_maps['arrayframe_I'] = 0.5*(self.maps['signal_fg_0_I']+self.maps['signal_fg_1_I']+self.maps['signal_fg_2_I']+self.maps['signal_fg_3_I'])

		# transform Q and U into proper coordinates
		meanPA = self.primary_header['MEAN_PA']
		meanEL = self.primary_header['MEAN_EL']
		ep_prime = 0.

		psi_angle = np.deg2rad((2.*meanPA)+(2.*meanEL)+(2*ep_prime))
		self.psi_angle = psi_angle

		# rotate the maps

		self.pol_maps['EQframe_Q'] = (np.cos(psi_angle)*self.pol_maps['arrayframe_Q'])+(np.sin(psi_angle)*self.pol_maps['arrayframe_U'])
		self.pol_maps['EQframe_U'] = (np.sin(psi_angle)*self.pol_maps['arrayframe_Q'])-(np.cos(psi_angle)*self.pol_maps['arrayframe_U'])
		self.pol_maps['EQframe_I'] = self.pol_maps['arrayframe_I']
		
		self.pol_maps['weight_Q'] = 1./((np.cos(psi_angle)**2*(1./self.maps['weight_fg_0_I']))+(np.sin(psi_angle)**2*(1./self.maps['weight_fg_1_I']))+(np.cos(psi_angle)**2*(1./self.maps['weight_fg_2_I']))+(np.sin(psi_angle)**2*(1./self.maps['weight_fg_3_I'])))
		self.pol_maps['weight_U'] = 1./((np.sin(psi_angle)**2*(1./self.maps['weight_fg_0_I']))+(np.cos(psi_angle)**2*(1./self.maps['weight_fg_1_I']))+(np.sin(psi_angle)**2*(1./self.maps['weight_fg_2_I']))+(np.cos(psi_angle)**2*(1./self.maps['weight_fg_3_I'])))
		self.pol_maps['weight_I'] = 1./((1./self.maps['weight_fg_0_I'])+(1./self.maps['weight_fg_1_I'])+(1./self.maps['weight_fg_2_I'])+(1./self.maps['weight_fg_3_I']))

		self.pol_maps['sig2noise_Q'] = self.pol_maps['EQframe_Q'] / np.sqrt(1./self.pol_maps['weight_Q']) #(1./np.sqrt(2))*(self.maps['sig2noise_fg_2_I']+self.maps['sig2noise_fg_0_I'])
		self.pol_maps['sig2noise_U'] = self.pol_maps['EQframe_U'] / np.sqrt(1./self.pol_maps['weight_U']) #(1./np.sqrt(2))*(self.maps['sig2noise_fg_3_I']+self.maps['sig2noise_fg_1_I'])
		self.pol_maps['sig2noise_I'] = self.pol_maps['EQframe_I'] / np.sqrt(1./self.pol_maps['weight_I']) #(1./np.sqrt(4))*(self.maps['sig2noise_fg_3_I']+self.maps['sig2noise_fg_2_I']+self.maps['sig2noise_fg_1_I']+self.maps['sig2noise_fg_0_I'])

		self.pol_maps['EQframe_P'] = np.sqrt(self.pol_maps['EQframe_Q']**2+self.pol_maps['EQframe_U']**2)

		self.pol_maps['EQframe_P_noise'] = (1./self.pol_maps['EQframe_P'])*np.sqrt((self.pol_maps['EQframe_Q']**2*(1./self.pol_maps['weight_Q']))+(self.pol_maps['EQframe_U']**2*(1./self.pol_maps['weight_U'])))
		
		nonzeroI = np.where(self.pol_maps['arrayframe_I']!=0)
		tmppmap = enmap.zeros(self.pol_maps['EQframe_P'].shape,self.pol_maps['EQframe_P'].wcs)
		tmppmap[nonzeroI] = self.pol_maps['EQframe_P'][nonzeroI]/self.pol_maps['arrayframe_I'][nonzeroI]
		self.pol_maps['EQframe_p'] = tmppmap

		self.pol_maps['EQframe_phi'] = 0.5*np.arctan2(self.pol_maps['EQframe_U'],self.pol_maps['EQframe_Q'])

		# make cut mask

	def generate_mask(self,sig2noisecut):

		#sig2noisecut = 10.
		self.mask_maps = {}
		
		Qsig2noisecut= enmap.ones(self.pol_maps['sig2noise_Q'].shape,self.pol_maps['sig2noise_Q'].wcs)
		Qsig2noisecut[np.where(abs(self.pol_maps['sig2noise_Q'])<sig2noisecut)] = float('nan')
		self.mask_maps['Q_mask'] = Qsig2noisecut

		Usig2noisecut= enmap.ones(self.pol_maps['sig2noise_U'].shape,self.pol_maps['sig2noise_U'].wcs)
		Usig2noisecut[np.where(abs(self.pol_maps['sig2noise_U'])<sig2noisecut)] = float('nan')
		self.mask_maps['U_mask'] = Usig2noisecut

		self.mask_maps['total_mask'] = Qsig2noisecut*Usig2noisecut
		Isig2noisecut= enmap.ones(self.pol_maps['sig2noise_I'].shape,self.pol_maps['sig2noise_I'].wcs)
		Isig2noisecut[np.where(abs(self.pol_maps['sig2noise_I'])<sig2noisecut)] = float('nan')
		self.mask_maps['I_mask'] = Isig2noisecut

		
	def generate_smoothed_maps(self,smooth_fwhm):
		self.pol_maps['EQframe_Q_smoothed'] = enmap.smooth_gauss(self.pol_maps['EQframe_Q'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['EQframe_U_smoothed'] = enmap.smooth_gauss(self.pol_maps['EQframe_U'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['EQframe_I_smoothed'] = enmap.smooth_gauss(self.pol_maps['EQframe_I'],np.deg2rad(smooth_fwhm)/2.355)

		self.pol_maps['weight_Q_smoothed'] = enmap.smooth_gauss(self.pol_maps['weight_Q'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['weight_U_smoothed'] = enmap.smooth_gauss(self.pol_maps['weight_U'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['weight_I_smoothed'] = enmap.smooth_gauss(self.pol_maps['weight_I'],np.deg2rad(smooth_fwhm)/2.355)

		self.pol_maps['sig2noise_Q_smoothed'] = enmap.smooth_gauss(self.pol_maps['sig2noise_Q'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['sig2noise_U_smoothed'] = enmap.smooth_gauss(self.pol_maps['sig2noise_U'],np.deg2rad(smooth_fwhm)/2.355)
		self.pol_maps['sig2noise_I_smoothed'] = enmap.smooth_gauss(self.pol_maps['sig2noise_I'],np.deg2rad(smooth_fwhm)/2.355)

		self.pol_maps['EQframe_P_smoothed'] = np.sqrt(self.pol_maps['EQframe_Q_smoothed']**2+self.pol_maps['EQframe_U_smoothed']**2)
		self.pol_maps['EQframe_P_noise_smoothed'] = enmap.smooth_gauss(self.pol_maps['EQframe_P_noise'],np.deg2rad(smooth_fwhm)/2.355)
		nonzeroI = np.where(self.pol_maps['EQframe_I_smoothed']!=0)
		tmppmap = enmap.zeros(self.pol_maps['EQframe_P_smoothed'].shape,self.pol_maps['EQframe_P_smoothed'].wcs)
		tmppmap[nonzeroI] = self.pol_maps['EQframe_P_smoothed'][nonzeroI]/self.pol_maps['EQframe_I_smoothed'][nonzeroI]
		self.pol_maps['EQframe_p_smoothed'] = tmppmap

		self.pol_maps['EQframe_phi_smoothed'] = 0.5*np.arctan2(self.pol_maps['EQframe_U_smoothed'],self.pol_maps['EQframe_Q_smoothed'])

	def generate_mask_smoothed_smoothed(self,sig2noisecut):

		#sig2noisecut = 10.
		
		Qsig2noisecut= enmap.ones(self.pol_maps['sig2noise_Q_smoothed'].shape,self.pol_maps['sig2noise_Q_smoothed'].wcs)
		Qsig2noisecut[np.where(abs(self.pol_maps['sig2noise_Q_smoothed'])<sig2noisecut)] = float('nan')
		self.mask_maps['Q_mask_smoothed'] = Qsig2noisecut

		Usig2noisecut= enmap.ones(self.pol_maps['sig2noise_U_smoothed'].shape,self.pol_maps['sig2noise_U_smoothed'].wcs)
		Usig2noisecut[np.where(abs(self.pol_maps['sig2noise_U_smoothed'])<sig2noisecut)] = float('nan')
		self.mask_maps['U_mask_smoothed'] = Usig2noisecut

		self.mask_maps['total_mask_smoothed'] = Qsig2noisecut*Usig2noisecut
		Isig2noisecut= enmap.ones(self.pol_maps['sig2noise_I_smoothed'].shape,self.pol_maps['sig2noise_I_smoothed'].wcs)
		Isig2noisecut[np.where(abs(self.pol_maps['sig2noise_I_smoothed'])<sig2noisecut)] = float('nan')
		Isig2noisecutneg= enmap.zeros(self.pol_maps['sig2noise_I_smoothed'].shape,self.pol_maps['sig2noise_I_smoothed'].wcs)
		Isig2noisecutneg[np.where(abs(self.pol_maps['sig2noise_I_smoothed'])<sig2noisecut)] = 1.
		self.mask_maps['I_mask_smoothed'] = Isig2noisecut

	def make_downgraded_maps(self,dgfactor):
		self.dgmaps = {}
		for key in self.maps.keys():
			self.dgmaps[key] = enmap.downgrade(self.maps[key],dgfactor)
		self.dgmaps['weight_fg_0_I'] = self.dgmaps['weight_fg_0_I']*(dgfactor**2)
		self.dgmaps['weight_fg_1_I'] = self.dgmaps['weight_fg_1_I']*(dgfactor**2)
		self.dgmaps['weight_fg_2_I'] = self.dgmaps['weight_fg_2_I']*(dgfactor**2)
		self.dgmaps['weight_fg_3_I'] = self.dgmaps['weight_fg_3_I']*(dgfactor**2)

		aframe_Q = self.dgmaps['signal_fg_0_I']-self.dgmaps['signal_fg_2_I']
		aframe_U = self.dgmaps['signal_fg_1_I']-self.dgmaps['signal_fg_3_I']
		aframe_I = 0.5*(self.dgmaps['signal_fg_0_I']+self.dgmaps['signal_fg_1_I']+self.dgmaps['signal_fg_2_I']+self.dgmaps['signal_fg_3_I'])
		
		eqframe_Q = (np.cos(self.psi_angle)*aframe_Q)+(np.sin(self.psi_angle)*aframe_U)
		eqframe_U = (np.sin(self.psi_angle)*aframe_Q)-(np.cos(self.psi_angle)*aframe_U)

		self.dgmaps['EQFrame_Q'] = eqframe_Q
		self.dgmaps['EQFrame_U'] = eqframe_U
		self.dgmaps['EQFrame_I'] = aframe_I
		
		eqframe_weight_Q = 1./((np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_0_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_2_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_1_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_3_I']))
		eqframe_weight_U = 1./((np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_0_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_2_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_1_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_3_I']))
		eqframe_weight_I = 1./((1./self.dgmaps['weight_fg_0_I'])+(1./self.dgmaps['weight_fg_1_I'])+(1./self.dgmaps['weight_fg_2_I'])+(1./self.dgmaps['weight_fg_3_I']))

		self.dgmaps['EQFrame_Q_weight'] = eqframe_weight_Q
		self.dgmaps['EQFrame_U_weight'] = eqframe_weight_U
		self.dgmaps['EQFrame_I_weight'] = eqframe_weight_I
		
		Pmap = np.sqrt(eqframe_Q**2+eqframe_U**2)
		Pmap_weight = Pmap**2/((eqframe_Q**2/eqframe_weight_Q)+(eqframe_U**2/eqframe_weight_U))
		Pmap_noise = 1/np.sqrt(Pmap_weight)

		self.dgmaps['EQFrame_P'] = Pmap
		self.dgmaps['EQFrame_P_weight'] = Pmap_weight
		self.dgmaps['EQFrame_P_noise'] = Pmap_noise

		tmppmap = enmap.zeros(Pmap.shape,Pmap.wcs)
		nonzeroItmp = np.where(self.dgmaps['EQFrame_I']!=0)
		tmppmap[nonzeroItmp] = Pmap[nonzeroItmp]/self.dgmaps['EQFrame_I'][nonzeroItmp]

		self.dgmaps['EQFrame_p'] = tmppmap

		phi_map = 0.5*np.arctan2(eqframe_U,eqframe_Q)
		self.dgmaps['EQFrame_Phi'] = phi_map

		part_phi_part_Q = -0.5*(1./(1.+(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q'])**2))*(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q']**2)
		part_phi_part_U = 0.5*(1./(1.+(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q'])**2))*(1./self.dgmaps['EQFrame_Q'])

		phi_weight = 1./(((part_phi_part_Q)**2*(1./self.dgmaps['EQFrame_Q_weight']))+((part_phi_part_U)**2*self.dgmaps['EQFrame_U_weight']))
		phi_noise = 1./np.sqrt(phi_weight)
		self.dgmaps['EQFrame_Phi_weight'] = phi_weight
		self.dgmaps['EQFrame_Phi_noise'] = phi_noise

	def make_downgraded_maps_v2(self,dgfactor):
		self.dgmaps = {}

		self.dgmaps['weight_fg_0_I'] = enmap.downgrade(self.maps['weight_fg_0_I'],dgfactor)*(dgfactor**2)
		self.dgmaps['weight_fg_1_I'] = enmap.downgrade(self.maps['weight_fg_1_I'],dgfactor)*(dgfactor**2)
		self.dgmaps['weight_fg_2_I'] = enmap.downgrade(self.maps['weight_fg_2_I'],dgfactor)*(dgfactor**2)
		self.dgmaps['weight_fg_3_I'] = enmap.downgrade(self.maps['weight_fg_3_I'],dgfactor)*(dgfactor**2)

		tmpsigfg0 = self.maps['signal_fg_0_I']*self.maps['weight_fg_0_I']
		tmpsigfg0dg = enmap.downgrade(tmpsigfg0,dgfactor)*(dgfactor**2)/self.dgmaps['weight_fg_0_I']
		self.dgmaps['signal_fg_0_I'] = tmpsigfg0dg

		tmpsigfg1 = self.maps['signal_fg_1_I']*self.maps['weight_fg_1_I']
		tmpsigfg1dg = enmap.downgrade(tmpsigfg1,dgfactor)*(dgfactor**2)/self.dgmaps['weight_fg_1_I']
		self.dgmaps['signal_fg_1_I'] = tmpsigfg1dg


		tmpsigfg2 = self.maps['signal_fg_2_I']*self.maps['weight_fg_2_I']
		tmpsigfg2dg = enmap.downgrade(tmpsigfg2,dgfactor)*(dgfactor**2)/self.dgmaps['weight_fg_2_I']
		self.dgmaps['signal_fg_2_I'] = tmpsigfg2dg

		tmpsigfg3 = self.maps['signal_fg_3_I']*self.maps['weight_fg_3_I']
		tmpsigfg3dg = enmap.downgrade(tmpsigfg3,dgfactor)*(dgfactor**2)/self.dgmaps['weight_fg_3_I']
		self.dgmaps['signal_fg_3_I'] = tmpsigfg3dg

		aframe_Q = self.dgmaps['signal_fg_0_I']-self.dgmaps['signal_fg_2_I']
		aframe_U = self.dgmaps['signal_fg_1_I']-self.dgmaps['signal_fg_3_I']
		aframe_I = 0.5*(self.dgmaps['signal_fg_0_I']+self.dgmaps['signal_fg_1_I']+self.dgmaps['signal_fg_2_I']+self.dgmaps['signal_fg_3_I'])
		
		self.dgmaps['AFrame_Q'] = aframe_Q
		self.dgmaps['AFrame_U'] = aframe_U
		self.dgmaps['AFrame_I'] = aframe_I

		eqframe_Q = (np.cos(self.psi_angle)*aframe_Q)+(np.sin(self.psi_angle)*aframe_U)
		eqframe_U = (np.sin(self.psi_angle)*aframe_Q)-(np.cos(self.psi_angle)*aframe_U)

		self.dgmaps['EQFrame_Q'] = eqframe_Q
		self.dgmaps['EQFrame_U'] = eqframe_U
		self.dgmaps['EQFrame_I'] = aframe_I
		
		eqframe_weight_Q = 1./((np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_0_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_2_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_1_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_3_I']))
		eqframe_weight_U = 1./((np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_0_I'])+(np.sin(self.psi_angle)**2/self.dgmaps['weight_fg_2_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_1_I'])+(np.cos(self.psi_angle)**2/self.dgmaps['weight_fg_3_I']))
		eqframe_weight_I = 1./((1./self.dgmaps['weight_fg_0_I'])+(1./self.dgmaps['weight_fg_1_I'])+(1./self.dgmaps['weight_fg_2_I'])+(1./self.dgmaps['weight_fg_3_I']))

		self.dgmaps['EQFrame_Q_weight'] = eqframe_weight_Q
		self.dgmaps['EQFrame_U_weight'] = eqframe_weight_U
		self.dgmaps['EQFrame_I_weight'] = eqframe_weight_I
		
		Pmap = np.sqrt(eqframe_Q**2+eqframe_U**2)
		Pmap_weight = Pmap**2/((eqframe_Q**2/eqframe_weight_Q)+(eqframe_U**2/eqframe_weight_U))
		Pmap_noise = 1/np.sqrt(Pmap_weight)

		self.dgmaps['EQFrame_P'] = Pmap
		self.dgmaps['EQFrame_P_weight'] = Pmap_weight
		self.dgmaps['EQFrame_P_noise'] = Pmap_noise

		phi_map = 0.5*np.arctan2(eqframe_U,eqframe_Q)
		self.dgmaps['EQFrame_Phi'] = phi_map

		tmppmap = enmap.zeros(Pmap.shape,Pmap.wcs)
		nonzeroItmp = np.where(self.dgmaps['EQFrame_I']!=0)
		tmppmap[nonzeroItmp] = Pmap[nonzeroItmp]/self.dgmaps['EQFrame_I'][nonzeroItmp]

		self.dgmaps['EQFrame_p'] = tmppmap

		part_phi_part_Q = -0.5*(1./(1.+(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q'])**2))*(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q']**2)
		part_phi_part_U = 0.5*(1./(1.+(self.dgmaps['EQFrame_U']/self.dgmaps['EQFrame_Q'])**2))*(1./self.dgmaps['EQFrame_Q'])

		phi_weight = 1./(((part_phi_part_Q)**2*(1./self.dgmaps['EQFrame_Q_weight']))+((part_phi_part_U)**2*self.dgmaps['EQFrame_U_weight']))
		phi_noise = 1./np.sqrt(phi_weight)
		self.dgmaps['EQFrame_Phi_weight'] = phi_weight
		self.dgmaps['EQFrame_Phi_noise'] = phi_noise
		
  