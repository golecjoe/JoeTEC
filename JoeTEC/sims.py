import numpy as np
from astropy.io import fits
from pixell import enmap, wcsutils
from astropy import units as u
import camb
import os

try:
	from .cosmo import ang_diam_dist, delta_I_per_y_kSZ, delta_I_per_y_tSZ
except ImportError:
	from cosmo import ang_diam_dist, delta_I_per_y_kSZ, delta_I_per_y_tSZ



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
