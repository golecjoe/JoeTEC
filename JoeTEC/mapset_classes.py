import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from pixell import enmap
from scipy.optimize import minimize
from astropy import units as u
from astropy.wcs import WCS

try:
	from .map_utils import gaussian_2D, beam_fit_chisquare
except ImportError:
	from map_utils import gaussian_2D, beam_fit_chisquare


def print_results(results_array):
	print('Success? = ',results_array.success)
	print('RA fit = ',results_array.x[0]*3600.,'arcsec')
	print('DEC fit = ',results_array.x[1]*3600.,'arcsec')
	print('FWHM1 fit = ',results_array.x[2]*3600.,'arcsec')
	print('FWHM2 fit = ',results_array.x[3]*3600.,'arcsec')
	print('Theta fit = ',results_array.x[4])
	print('AMP fit = ',results_array.x[5],' mJy')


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
		theta_guess=0., amp_guess=None,bounds=None):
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
			tmpresults = gaussian_2D(self.submaps['signal_I'],[results.x[0],results.x[1]],[results.x[2],results.x[3]],results.x[4],results.x[5])
			self.fitted_beam = tmpresults
			return results

	def fit_2DGaussian_sourcefinder(self,mapstr = 'signal_I',
		gauss_center_guess=np.array([0.,0.]),fwhms_guess=np.array([5./3600,5./3600.]),
		theta_guess=0., amp_guess=None,bounds=None):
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
			fig.colorbar(img, ax=ax, orientation="vertical", shrink=0.5)
			ax.set_title(name)
		
			# Set WCS coordinate labels
			ax.set_xlabel("RA")
			ax.set_ylabel("Dec")
		
		plt.tight_layout()
		plt.subplots_adjust(hspace=-0.3) 
		plt.show()


class minkasi_maps:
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
				
				tmpimage = hdu.data[:,:]
				tmpheader = hdu.header.copy()
				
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
		theta_guess=0., amp_guess=None,bounds=None):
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
			tmpresults = gaussian_2D(self.submaps['signal_I'],[results.x[0],results.x[1]],[results.x[2],results.x[3]],results.x[4],results.x[5])
			self.fitted_beam = tmpresults
			return results

	def fit_2DGaussian_sourcefinder(self,mapstr = 'signal_I',
		gauss_center_guess=np.array([0.,0.]),fwhms_guess=np.array([5./3600,5./3600.]),
		theta_guess=0., amp_guess=None,bounds=None):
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
			fig.colorbar(img, ax=ax, orientation="vertical", shrink=0.5)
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
		

