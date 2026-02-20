import numpy as np
from astropy.io import fits
from astropy.table import Table
import matplotlib.pyplot as plt
from pixell import enmap, enplot, reproject, utils, curvedsky,wcsutils 
from matplotlib import cm
from scipy.optimize import curve_fit,minimize
from scipy.linalg import sqrtm
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
import matplotlib as mpl
import netCDF4 as nc
from zernike import RZern



def eshow(x,savefig=None,**kwargs): 
	''' Define a function to help us plot the maps neatly '''
	plots = enplot.get_plots(x, **kwargs)
	if savefig is not None:
		enplot.write(savefig,plots)
	enplot.show(plots, method = 'ipython')
	
def make_mask_enmap(testmap,radius_deg,centervals = None,apod_width = None):

	opos0 = testmap.posmap()
	dec0, ra0 = opos0[0,:,:],  opos0[1,:,:]

	# get centers
	if centervals is not None:
		ra_cent0 = np.deg2rad(centervals[0])
		dec_cent0 = np.deg2rad(centervals[1])
		
	else:
		ra_cent0 = np.mean(ra0)
		dec_cent0 = np.mean(dec0)

	ra0_centered = np.rad2deg(ra0 - ra_cent0)
	dec0_centered = np.rad2deg(dec0 - dec_cent0)

	radsquared = ra0_centered**2 + dec0_centered**2


	rad1 = radius_deg


	innercircle = np.where(radsquared<=rad1**2)

	maskarray = np.zeros(radsquared.shape)

	maskarray[innercircle[0],innercircle[1]] = 1.0
	
	mask_map = enmap.enmap(maskarray, wcs=testmap.wcs)
	
	if apod_width is None:
		return mask_map
	else:
		apodmask = enmap.apod_mask(mask_map, width=np.deg2rad(apod_width))

		return apodmask

def make_mask_enmap_smoothtophat(testmap,radius_deg,centervals = None,rolloffindex = 4.):

	opos0 = testmap.posmap()
	dec0, ra0 = opos0[0,:,:],  opos0[1,:,:]

	# get centers
	if centervals is not None:
		ra_cent0 = np.deg2rad(centervals[0])
		dec_cent0 = np.deg2rad(centervals[1])
		
	else:
		ra_cent0 = np.mean(ra0)
		dec_cent0 = np.mean(dec0)

	ra0_centered = np.rad2deg(ra0 - ra_cent0)
	dec0_centered = np.rad2deg(dec0 - dec_cent0)

	radsquared = ra0_centered**2 + dec0_centered**2

	r_array = np.sqrt(radsquared)
	rad1 = radius_deg

	maskarray = np.exp(-((r_array)/rad1)**rolloffindex)

	
	mask_map = enmap.enmap(maskarray, wcs=testmap.wcs)
	

	return mask_map
	
def make_mask_cutoutsource(testmap,sourcera,sourcedec,cutoutradius,apod_width = None):

	opos0 = testmap.posmap()
	dec0, ra0 = opos0[0,:,:],  opos0[1,:,:]

	# get centers
	
	
	ra_cent0 = sourcera
	dec_cent0 = sourcedec

	ra0_centered = np.rad2deg(ra0 - ra_cent0)
	dec0_centered = np.rad2deg(dec0 - dec_cent0)

	radsquared = ra0_centered**2 + dec0_centered**2


	rad1 = cutoutradius


	innercircle = np.where(radsquared<=rad1**2)

	maskarray = np.ones(radsquared.shape)

	maskarray[innercircle[0],innercircle[1]] = 0.0
	
	mask_map = enmap.enmap(maskarray, wcs=testmap.wcs)
	
	if apod_width is None:
		return mask_map
	else:
		apodmask = enmap.apod_mask(mask_map, width=np.deg2rad(apod_width))

		return apodmask
	
def compute_flux_peakval(testmap, plothist = False, plotcenter = False):
	ravelmap = np.ravel(testmap)
	nonzeroselect = np.where(ravelmap!=0.)[0]

	histar, binsar =np.histogram(ravelmap[nonzeroselect], bins=50)

	maxpixelvalue = np.amax(ravelmap[nonzeroselect])
	#print(maxpixelvalue)
	
	if plothist:
		plt.figure()
		plt.hist(ravelmap[nonzeroselect],bins =binsar)
		plt.plot([maxpixelvalue,maxpixelvalue],[0,np.max(histar)],c='k')
		plt.xlabel('Pixel Value (mJy/beam)')
		plt.show()

	maxvaluepixels = np.where(testmap[:,:]==maxpixelvalue)
	
	#print(maxvaluepixels)
	
	if plotcenter:
		plt.figure(figsize=(12,7.5))
		plt.imshow(testmap[:,:],vmin=np.amin(testmap[:,:]),vmax=np.amax(testmap[:,:]))
		plt.plot([maxvaluepixels[1]],[maxvaluepixels[0]],'*',ms=10,c='k')
		plt.show()
	
	maxvalue_skycoords = enmap.pix2sky(testmap.shape, testmap.wcs, [maxvaluepixels[0],maxvaluepixels[1]])

	#print(np.rad2deg(maxvalue_skycoords))
	
	return maxpixelvalue, maxvalue_skycoords, maxvaluepixels

def read_in_three_maps(map1path, map2path, map3path):
	Map1 = enmap.read_map(map1path)
	Map1 = enmap.enmap(Map1)

	Map2 = enmap.read_map(map2path)
	Map2 = enmap.enmap(Map2)
	
	Map3 = enmap.read_map(map3path)
	Map3 = enmap.enmap(Map3)
	
	return Map1, Map2, Map3

def convert_map_from_mJyperbeam_2_K(testmap,freq_in_GHz):
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	if freq_in_GHz == 150.:
		beam_fwhm_a2000 = 10.*u.arcsec
		beam_sigma_a2000 = beam_fwhm_a2000 * fwhm_to_sigma
		omega_B_a2000 = 2 * np.pi * beam_sigma_a2000**2
		mJyperbeam2MJypersrconvert_a2000 = (1*u.mJy/u.beam).to(u.MJy/u.sr, equivalencies=u.beam_angular_area(omega_B_a2000))  
		MJypersr2uKcmb_a2000 = (1*u.MJy/u.sr).to(u.K, equivalencies=u.thermodynamic_temperature(freq_in_GHz*u.GHz))  
		overalconvert_mJyperbeam2uK_a2000 = (mJyperbeam2MJypersrconvert_a2000*MJypersr2uKcmb_a2000).value
		convertfacforfunc = overalconvert_mJyperbeam2uK_a2000
	elif freq_in_GHz == 220.:
		beam_fwhm_a1400 = 6.*u.arcsec
		beam_sigma_a1400 = beam_fwhm_a1400 * fwhm_to_sigma
		omega_B_a1400 = 2 * np.pi * beam_sigma_a1400**2
		mJyperbeam2MJypersrconvert_a1400 = (1*u.mJy/u.beam).to(u.MJy/u.sr, equivalencies=u.beam_angular_area(omega_B_a1400))  
		MJypersr2uKcmb_a1400 = (1*u.MJy/u.sr).to(u.K, equivalencies=u.thermodynamic_temperature(freq_in_GHz*u.GHz))  
		overalconvert_mJyperbeam2uK_a1400 = (mJyperbeam2MJypersrconvert_a1400*MJypersr2uKcmb_a1400).value
		convertfacforfunc = overalconvert_mJyperbeam2uK_a1400
	elif freq_in_GHz == 280.:
		beam_fwhm_a1100 = 5.*u.arcsec
		beam_sigma_a1100 = beam_fwhm_a1100 * fwhm_to_sigma
		omega_B_a1100 = 2 * np.pi * beam_sigma_a1100**2
		mJyperbeam2MJypersrconvert_a1100 = (1*u.mJy/u.beam).to(u.MJy/u.sr, equivalencies=u.beam_angular_area(omega_B_a1100))  
		MJypersr2uKcmb_a1100 = (1*u.MJy/u.sr).to(u.K, equivalencies=u.thermodynamic_temperature(280.*u.GHz))  
		overalconvert_mJyperbeam2uK_a1100 = (mJyperbeam2MJypersrconvert_a1100*MJypersr2uKcmb_a1100).value
		convertfacforfunc = overalconvert_mJyperbeam2uK_a1100
		
	convert_enmap = enmap.full(testmap.shape,testmap.wcs,convertfacforfunc)
	return testmap*convert_enmap

def enmaps_from_fits(path2fits, full_out = False, print_primary = False):
	fits_file = fits.open(path2fits)
	if print_primary:
		print(repr(fits_file[0].header))
	signal_enmap = enmap.enmap(fits_file[1].data,wcs = WCS(header=fits_file[1].header))
	weights_enmap = enmap.enmap(fits_file[2].data,wcs = WCS(header=fits_file[2].header))
	coverage_enmap = enmap.enmap(fits_file[3].data,wcs = WCS(header=fits_file[3].header))
	sig2noise_enmap = enmap.enmap(fits_file[4].data,wcs = WCS(header=fits_file[4].header))
	if full_out:
		return signal_enmap, weights_enmap, coverage_enmap, sig2noise_enmap
	else:
		return signal_enmap
	
def plot_enmap(tmpmap,plot_vmin = None,plot_vmax = None,save_fig_name = None,cbar_label=None,plot_title=None,xlims=None,ylims=None):
	corners_tmp = np.rad2deg(enmap.corners(tmpmap.shape,tmpmap.wcs))
	imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
	fig=plt.figure(figsize=(8,8))
	im = plt.imshow(tmpmap,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax)
	plt.xticks(fontsize=10)
	plt.yticks(fontsize=10)
	plt.xlabel('Right Ascension (deg)')
	plt.ylabel('Declination (deg)')
	plt.title(plot_title)
	plt.xlim(xlims)
	plt.ylim(ylims)
	cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.7])
	cbar = fig.colorbar(im, cax=cbar_ax)
	cbar.set_label(label=cbar_label,rotation=270,labelpad=15,fontsize=14)    
	if save_fig_name is not None:
		plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
	
	plt.show()

def make_mJyperbeam2uK_factors(a2000_beamfwhm = 10.,a1400_beamfwhm = 6.,a1100_beamfwhm = 5.):
	# make factors to convert to uK

	a2000_fwhm = a2000_beamfwhm*u.arcsec
	a1400_fwhm = a1400_beamfwhm*u.arcsec
	a1100_fwhm = a1100_beamfwhm*u.arcsec

	beam_fwhm = a2000_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 150. * u.GHz

	convert_a2000_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value
	#convert_a2000_mJyperbeam2uK = (1*u.Jy/omega_B).to(u.uK, equivalencies=u.brightness_temperature(nu))


	beam_fwhm = a1400_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 220. * u.GHz

	convert_a1400_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value

	beam_fwhm = a1100_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 280. * u.GHz

	convert_a1100_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value
	
	return convert_a2000_mJyperbeam2uK, convert_a1400_mJyperbeam2uK, convert_a1100_mJyperbeam2uK

def make_mJyperbeam2mK_RJ_factors(a2000_beamfwhm = 10.,a1400_beamfwhm = 6.,a1100_beamfwhm = 5.):
	# make factors to convert to uK

	a2000_fwhm = a2000_beamfwhm*u.arcsec
	a1400_fwhm = a1400_beamfwhm*u.arcsec
	a1100_fwhm = a1100_beamfwhm*u.arcsec

	beam_fwhm = a2000_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 150. * u.GHz

	#convert_a2000_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value
	convert_a2000_mJyperbeam2uK = ((1*u.Jy/omega_B).to(u.mK, equivalencies=u.brightness_temperature(nu))).value


	beam_fwhm = a1400_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 220. * u.GHz

	#convert_a1400_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value
	convert_a1400_mJyperbeam2uK = ((1*u.Jy/omega_B).to(u.mK, equivalencies=u.brightness_temperature(nu))).value


	beam_fwhm = a1100_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B = 2 * np.pi * beam_sigma**2

	nu = 280. * u.GHz

	#convert_a1100_mJyperbeam2uK = ((u.mJy/omega_B).to(u.uK , equivalencies=u.thermodynamic_temperature(nu))).value
	convert_a1100_mJyperbeam2uK = ((1*u.Jy/omega_B).to(u.mK, equivalencies=u.brightness_temperature(nu))).value

	
	return convert_a2000_mJyperbeam2uK, convert_a1400_mJyperbeam2uK, convert_a1100_mJyperbeam2uK

def gaussian_2D(themap, center_pos,fwhms,theta_deg,amp):
	test_map0 = themap
	opos0 = test_map0.posmap()
	dec0, ra0 = opos0[0,:,:],  opos0[1,:,:]

	# get centers
	ra_cent0 = np.deg2rad(center_pos[0])
	dec_cent0 = np.deg2rad(center_pos[1])
	
	fwhm1_rad = np.deg2rad(fwhms[0])
	fwhm2_rad = np.deg2rad(fwhms[1])
	
	ra_sig = fwhm1_rad/(2.*np.sqrt(2.*np.log(2)))
	dec_sig = fwhm2_rad/(2.*np.sqrt(2.*np.log(2)))
	
	theta = np.deg2rad(theta_deg)
	
	a = (np.cos(theta)**2/(2*ra_sig**2))+(np.sin(theta)**2/(2*dec_sig**2))
	b = (np.sin(2*theta)/(4*ra_sig**2))-(np.sin(2*theta)/(4*dec_sig**2))
	c = (np.sin(theta)**2/(2*ra_sig**2))+(np.cos(theta)**2/(2*dec_sig**2))
	
	
	ra_args = (ra0-ra_cent0)#**2
	dec_args = (dec0-dec_cent0)#**2
	
	farg = -((a*ra_args**2)+(2*b*ra_args*dec_args)+(c*dec_args**2))
	
	exp_arg = -((ra_args**2/(2*ra_sig**2))+(dec_args**2/(2*dec_sig**2)))
	
	beam = np.exp(farg)
	# beam = (beam/np.sum(beam))
	# beam = beam/np.amax(beam)
	beam = amp*(beam)
	
	beam_map = enmap.enmap(beam, wcs=themap.wcs)
	
	return beam_map

def beam_fit_chisquare(beam_params,beammap_map):
	center_pos1,center_pos2,fwhm1,fwhm2,theta_deg,amp = beam_params[0],beam_params[1],beam_params[2],beam_params[3],beam_params[4],beam_params[5]
	testbeam = gaussian_2D(beammap_map, [center_pos1,center_pos2],[fwhm1,fwhm2],theta_deg,amp)
	
	resids = beammap_map-testbeam
   
	rms = np.sqrt(np.mean(resids**2))
	
	return rms

def print_results(results_array):
	print('Success? = ',results_array.success)
	print('RA fit = ',results_array.x[0]*3600.,'arcsec')
	print('DEC fit = ',results_array.x[1]*3600.,'arcsec')
	print('FWHM1 fit = ',results_array.x[2]*3600.,'arcsec')
	print('FWHM2 fit = ',results_array.x[3]*3600.,'arcsec')
	print('Theta fit = ',results_array.x[4])
	print('AMP fit = ',results_array.x[5],' mJy')
	
def beam_fit_results(MAP, results_array):
	fitbeam = gaussian_2D(MAP, [results_array.x[0],results_array.x[1]],[results_array.x[2],results_array.x[3]],results_array.x[4],results_array.x[5])
	return fitbeam



def make_coordinate_grids(N,L):
	## make coordinate arrays on the aperature palne
	x,y = np.meshgrid(np.linspace(-L/2,L/2,N),  ## cartesian coordinates
					  np.linspace(-L/2,L/2,N))
	r = np.sqrt(x**2 + y**2)                    ## radial coordainte
	phi = np.arctan2(y,x)
	return(x,y,r,phi)

def gaussian(rarray,sig):
	return np.exp(-0.5*rarray**2/sig**2)#(1./(sig*np.sqrt(2.*np.pi)))*np.exp(-0.5*rarray**2/sig**2)
def edge_taper(rarray,diameter):
	tmparray = np.zeros(rarray.shape)
	tmparray[np.where(rarray<diameter/2.)]=1.
	return tmparray#(1./(sig*np.sqrt(2.*np.pi)))*np.exp(-0.5*rarray**2/sig**2)

def Fraunhofer(A,wavelength,delta_x):
	U = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(A)))
	angular_width = wavelength / delta_x  ## this is in radians
	angular_width *= 180./np.pi       ## this converts to degrees
	angular_width *= 60      ## this converts to arcmin
	#angular_width *= 60      ## this converts to arcsec
	return(angular_width,U)

def Convert_field_to_PSF(U):
	PSF = np.abs(U)**2
	PSF_temp= PSF #/ np.max(PSF)  ## peak normalized-- not the right thing for convolution... but is nice for seeing it
	## make a logrythmic version of the radiated power so we can better see faint features
	PSF_temp +=1e-25 ## avoid infinities by regularizing zeroes
	PSF_dB = 10#*np.log10(PSF_temp)
	return(PSF, PSF_dB)

# def simulate_beam(Nn,Ll,Aperture, ill, c,wavelength):
	
#     x,y,r,phi = make_coordinate_grids(Nn,Ll)

#     # make the leg obstruction

#     #figure out the legs better

#     xbins = x[0,:]
#     ybins = y[:,0]
	
#     cart = RZern(6)
#     n1, n2 = Aperture.shape[0], Aperture.shape[1]
#     ddx = np.linspace(-1.0, 1.0, n1)
#     ddy = np.linspace(-1.0, 1.0, n2)
#     xv, yv = np.meshgrid(ddx, ddy)
#     cart.make_cart_grid(xv, yv)

#     clen = len(np.zeros(cart.nk))
	
#     if len(c)!=clen:
#         print('The length of the input c vector is wrong!')
#         print('It needs to be ',clen)
#         return False
	
#     lzern = 50.
#     xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))

#     xzerndigit = np.digitize(xzern,xbins)
#     yzerndigit = np.digitize(yzern,ybins)

#     Phi = cart.eval_grid(c, matrix=True)

#     Phi[np.where(np.isnan(Phi)==True)] = 0.0



#     phase = A*0
#     phase[yzerndigit,xzerndigit] = Phi
#     #phase *= A
	
#     #A_complex = Aperture*ill*np.exp(RuzePhase*1j*4*np.pi*epoverlambda)*np.exp(phase*1j)
#     A_complex = Aperture*ill*np.exp(phase*1j)
#     angular_width,U = Fraunhofer(A_complex,wavelength,delta_x)
#     PSF,PSF_dB = Convert_field_to_PSF(U)
	
#     return PSF/np.amax(PSF)


cart = RZern(6)

def simulate_beam(Nn,Ll,Aperture, ill, c,wavelength,cart):
	
	x,y,r,phi = make_coordinate_grids(Nn,Ll)
	delta_x = Ll/Nn

	# make the leg obstruction

	#figure out the legs better

	xbins = x[0,:]
	ybins = y[:,0]
	
	#cart = RZern(6)
	n1, n2 = Aperture.shape[0], Aperture.shape[1]
	ddx = np.linspace(-1.0, 1.0, n1)
	ddy = np.linspace(-1.0, 1.0, n2)
	xv, yv = np.meshgrid(ddx, ddy)
	cart.make_cart_grid(xv, yv)

	clen = len(np.zeros(cart.nk))
	
	if len(c)!=clen:
		print('The length of the input c vector is wrong!')
		print('It needs to be ',clen)
		return False
	
	lzern = 50.
	xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))

	xzerndigit = np.digitize(xzern,xbins)
	yzerndigit = np.digitize(yzern,ybins)

	Phi = cart.eval_grid(c, matrix=True)

	Phi[np.where(np.isnan(Phi)==True)] = 0.0



	phase = Aperture*0
	phase[yzerndigit,xzerndigit] = Phi
	#phase *= A
	
	#A_complex = Aperture*ill*np.exp(RuzePhase*1j*4*np.pi*epoverlambda)*np.exp(phase*1j)
	A_complex = Aperture*ill*np.exp(phase*1j)
	angular_width,U = Fraunhofer(A_complex,wavelength,delta_x)
	PSF,PSF_dB = Convert_field_to_PSF(U)
	
	return PSF/np.amax(PSF)

def make_beam_areas_arcsec_squared(a2000_beamfwhm = 10.,a1400_beamfwhm = 6.,a1100_beamfwhm = 5.):
	# make factors to convert to uK

	a2000_fwhm = a2000_beamfwhm*u.arcsec
	a1400_fwhm = a1400_beamfwhm*u.arcsec
	a1100_fwhm = a1100_beamfwhm*u.arcsec

	beam_fwhm = a2000_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B_a2000 = 2 * np.pi * beam_sigma**2

	

	beam_fwhm = a1400_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B_a1400 = 2 * np.pi * beam_sigma**2


	beam_fwhm = a1100_fwhm
	fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
	beam_sigma = beam_fwhm * fwhm_to_sigma
	omega_B_a1100 = 2 * np.pi * beam_sigma**2
	
	return omega_B_a2000, omega_B_a1400, omega_B_a1100




#####################################

# more funcs


def plot_three_maps(tmp_a2000_map,tmp_a1400_map,tmp_a1100_map,tmp_vmin = None,tmp_vmax = None,cbar_label=None, save_fig_name = None):
	corners_a2000 = np.rad2deg(enmap.corners(tmp_a2000_map.shape,tmp_a2000_map.wcs))
	imextent_a2000 = [corners_a2000[0,1],corners_a2000[1,1],corners_a2000[0,0],corners_a2000[1,0]]

	corners_a1400 = np.rad2deg(enmap.corners(tmp_a1400_map.shape,tmp_a1400_map.wcs))
	imextent_a1400 = [corners_a1400[0,1],corners_a1400[1,1],corners_a1400[0,0],corners_a1400[1,0]]

	corners_a1100 = np.rad2deg(enmap.corners(tmp_a1100_map.shape,tmp_a1100_map.wcs))
	imextent_a1100 = [corners_a1100[0,1],corners_a1100[1,1],corners_a1100[0,0],corners_a1100[1,0]]

	fig =plt.figure(figsize=(14,10))
	plt.subplot(1,3,1)
	im =plt.imshow(tmp_a2000_map,extent=imextent_a2000,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks(fontsize=10)
	plt.title('2.0 mm',fontsize=14)

	plt.subplot(1,3,2)
	plt.imshow(tmp_a1400_map,extent=imextent_a1400,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks([])
	plt.title('1.4 mm',fontsize=14)

	plt.subplot(1,3,3)
	plt.imshow(tmp_a1100_map,extent=imextent_a1100,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks([])
	plt.title('1.1 mm',fontsize=14)

	cbar_ax = fig.add_axes([0.91, 0.326, 0.01, 0.33])
	cbar = fig.colorbar(im, cax=cbar_ax)
	cbar.set_label(label=cbar_label,rotation=270,labelpad=15,fontsize=14)
	if save_fig_name is not None:
		plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')

	plt.show()


def plot_beamfit(tmp_a2000_map,tmp_a1400_map,tmp_a1100_map,fit_a2000,fit_a1400,fit_a1100
				 ,tmp_vmin = None,tmp_vmax = None,cbar_label=None, save_fig_name = None
				 ,tmp_xlims = None,tmp_ylims = None):
	corners_a2000 = np.rad2deg(enmap.corners(tmp_a2000_map.shape,tmp_a2000_map.wcs))
	imextent_a2000 = [corners_a2000[0,1],corners_a2000[1,1],corners_a2000[0,0],corners_a2000[1,0]]

	corners_a1400 = np.rad2deg(enmap.corners(tmp_a1400_map.shape,tmp_a1400_map.wcs))
	imextent_a1400 = [corners_a1400[0,1],corners_a1400[1,1],corners_a1400[0,0],corners_a1400[1,0]]

	corners_a1100 = np.rad2deg(enmap.corners(tmp_a1100_map.shape,tmp_a1100_map.wcs))
	imextent_a1100 = [corners_a1100[0,1],corners_a1100[1,1],corners_a1100[0,0],corners_a1100[1,0]]

	if tmp_xlims is None:
		tmp_xlims1,tmp_xlims2 = None, None
		tmp_ylims1, tmp_ylims2 = None,None
	else:
		tmp_xlims1,tmp_xlims2 = tmp_xlims[0],tmp_xlims[1]
		tmp_ylims1,tmp_ylims2 = tmp_ylims[0],tmp_ylims[1]

	fig =plt.figure(figsize=(10,10))
	
	plt.subplot(3,3,1)
	im =plt.imshow(tmp_a2000_map,extent=imextent_a2000,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks(fontsize=10)
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	plt.title('Data',fontsize=14)

	plt.subplot(3,3,2)
	plt.imshow(fit_a2000,extent=imextent_a2000,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	plt.title('Fit',fontsize=14)

	plt.subplot(3,3,3)
	plt.imshow(tmp_a2000_map-fit_a2000,extent=imextent_a2000,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	plt.title('Residual',fontsize=14)

	plt.subplot(3,3,4)
	im =plt.imshow(tmp_a1400_map,extent=imextent_a1400,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks(fontsize=10)
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	plt.ylabel('El Offset (deg)',fontsize=14)

	plt.subplot(3,3,5)
	plt.imshow(fit_a1400,extent=imextent_a1400,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)

	plt.subplot(3,3,6)
	plt.imshow(tmp_a1400_map-fit_a1400,extent=imextent_a1400,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks([])
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)

	plt.subplot(3,3,7)
	im =plt.imshow(tmp_a1100_map,extent=imextent_a1100,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks(fontsize=10)
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	
	plt.subplot(3,3,8)
	plt.imshow(fit_a1100,extent=imextent_a1100,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)
	plt.xlabel('Az Offset (deg)', fontsize=14)

	plt.subplot(3,3,9)
	plt.imshow(tmp_a1100_map-fit_a1100,extent=imextent_a1100,origin='lower',vmin=tmp_vmin,vmax=tmp_vmax)
	plt.xticks(fontsize=10)
	plt.yticks([])
	plt.xlim(tmp_xlims1,tmp_xlims2)
	plt.ylim(tmp_ylims1,tmp_ylims2)


	cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.69])
	cbar = fig.colorbar(im, cax=cbar_ax)
	cbar.set_label(label=cbar_label,rotation=270,labelpad=15,fontsize=14)
	plt.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=None)
	
	
	plt.gcf().text(-0.04,0.75,'2.0 mm',fontsize=14)
	plt.gcf().text(-0.04,0.475,'1.4 mm',fontsize=14)
	plt.gcf().text(-0.04,0.21,'1.1 mm',fontsize=14)

	if save_fig_name is not None:
		plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')

	plt.show()

def make_LMT_aperture(N,L,wavelength):
	#N = 512 #256  ## number of samples in the aparture plane
	#L = 412.5296  ## lenght of the aperture plane in meters-- this must be bigger than field region.
			 ## NOTE-- L = N*Delta_x as defined in the text above 
	diam_primary = 50. ## the diameter of the primary in meters
	diam_secondary = 2.5 # diameter of the secondary in meters
	legwidths = 0.125 # quadrupod leg width in meters
	quadrupod_diam = 31. # diameter of circle defined by secondary suport

	delta_x = L / N

	print('Far Field Pix Size in arcsec ', (wavelength/(delta_x*N))*(180./np.pi)*3600.)

	###  make the coordinate grid
	x,y,r,phi = make_coordinate_grids(N,L)

	# make the leg obstruction

	#figure out the legs better

	xbins = x[0,:]
	ybins = y[:,0]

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

	A = np.ones([N,N])
	A[np.where(r>diam_primary/2)] = 0
	A[np.where(r<diam_secondary/2.)] = 0

	A[roty1_digitize,rotx1_digitize] = 0
	A[roty2_digitize,rotx2_digitize] = 0

	return A,r,phi


def make_truncated_map(signal,edges_mask,N):
	masked_signal = signal*edges_mask

	peak_pixel = np.where(masked_signal==np.amax(masked_signal))
	peak_row = peak_pixel[0][0]
	peak_col = peak_pixel[1][0]

	cutout_num_pix = 150

	peak_row_left_az = int((N/2.)-int(cutout_num_pix)*1)
	peak_row_right_az = int((N/2.)+int((cutout_num_pix)*1))

	peak_row_down_el = int((N/2.)-int(cutout_num_pix)*1)
	peak_row_up_el = int((N/2.)+int((cutout_num_pix)*1))


	left_pix_num = -N/2.
	right_pix_num = N/2.

	up_pix_num = -N/2.
	down_pix_num = N/2.

	trunc_signal = np.zeros([N,N])

	trunc_signal[peak_row_left_az:peak_row_right_az,peak_row_down_el:peak_row_up_el] = masked_signal[int(peak_row-cutout_num_pix):int(peak_row+cutout_num_pix),int(peak_col-cutout_num_pix):int(peak_col+cutout_num_pix)]
	return trunc_signal


def make_maps_enmap(tmpmap,N):
	
	w = WCS(naxis=2)
	w.wcs.crpix = [N/2., N/2.]
	w.wcs.cdelt = np.array([(1./3600.), 1./3600.])
	w.wcs.crval = [0, 0]
	w.wcs.ctype = ["RA---CAR", "DEC--CAR"]
	
	tmpmap_enmap = enmap.enmap(tmpmap,wcs=w)
	return tmpmap_enmap

def get_aperture_phase(N,phase_length_in_meters,cart,aperture,results):
	phase_len = phase_length_in_meters
	
	x,y,r,phi = make_coordinate_grids(N,phase_len)
	
	# make the leg obstruction
	
	#figure out the legs better
	
	xbins = x[0,:]
	ybins = y[:,0]
	
	#cart = RZern(3)
	n1, n2 = aperture.shape[0], aperture.shape[1]
	ddx = np.linspace(-1.0, 1.0, n1)
	ddy = np.linspace(-1.0, 1.0, n2)
	xv, yv = np.meshgrid(ddx, ddy)
	cart.make_cart_grid(xv, yv)
	
	clen = len(np.zeros(cart.nk))
	
	
	
	lzern = 50.
	xzern, yzern = np.meshgrid(np.linspace(-lzern/2,lzern/2,n1), np.linspace(-lzern/2,lzern/2,n2))
	
	xzerndigit = np.digitize(xzern,xbins)
	yzerndigit = np.digitize(yzern,ybins)
	
	Phi = cart.eval_grid(results, matrix=True)
	
	Phi[np.where(np.isnan(Phi)==True)] = 0.0
	
	
	
	phase = aperture*0
	phase[yzerndigit,xzerndigit] = Phi
	return phase



def get_power_better(k_maps, window, func = np.real):
	'''The 2D power spectrum for a set of fourier null maps

	a: 0, 1, or 2 for I, Q, U
	b: 0, 1, or 2 for I, Q, U
	window: apodized boundary window for the patch'''
	n = len(k_maps)

	# Extract I, Q, U components    
	ka_map = k_maps[:]
	kb_map = k_maps[:]

	# Get squared apodization
	w2 = np.mean(window**2)

	# Note the denominator is n*(n-1)
	power = 1/n/(n-1) * enmap.samewcs(np.sum(ka_map * np.conj(kb_map), axis = 0), ka_map)
	
	# As in previous notebooks, "correct" the power level with this apodization factor
	return func(power) / w2

def get_power_better_cross(k_mapa,k_mapb, window, func = np.real):
	'''The 2D power spectrum for a set of fourier null maps

	a: 0, 1, or 2 for I, Q, U
	b: 0, 1, or 2 for I, Q, U
	window: apodized boundary window for the patch'''
	n = len(k_mapa)

	# Extract I, Q, U components    
	ka_map = k_mapa[:]
	kb_map = k_mapb[:]

	# Get squared apodization
	w2 = np.mean(window**2)

	# Note the denominator is n*(n-1)
	power = 1/n/(n-1) * enmap.samewcs(np.sum(ka_map * np.conj(kb_map), axis = 0), ka_map)
	
	# As in previous notebooks, "correct" the power level with this apodization factor
	return func(power) / w2

def make_2D_power_spec_better(k_maps,testmap,themask):
	
	P_auto = enmap.enmap(get_power_better(k_maps, themask),wcs=enmap.lwcs(testmap.shape, testmap.wcs))
	lvals = enmap.lmap(testmap.shape, testmap.wcs)
	
	return enmap.fftshift(P_auto),enmap.fftshift(lvals)

def make_2D_power_spec_better_cross(k_mapa,k_mapb,testmap,themask):
	
	P_auto = enmap.enmap(get_power_better_cross(k_mapa,k_mapb, themask),wcs=enmap.lwcs(testmap.shape, testmap.wcs))
	lvals = enmap.lmap(testmap.shape, testmap.wcs)
	
	return enmap.fftshift(P_auto),enmap.fftshift(lvals)

def make_enmap_from_citlali_fits(filepath,hdlindex=1):
	fitsfile = fits.open(filepath)
	modsignalimage = fitsfile[hdlindex].data[0,0,:,:]
	tmpheader = fitsfile[hdlindex].header.copy()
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
	
	tmpenmap = enmap.enmap(modsignalimage,wcs=tmpwcs)
	return tmpenmap

class CitlaliMaps:
	def __init__(self):
		self.maps = {}
	def add_map(self,path2fits,map_name):
		self.maps[map_name] = make_enmap_from_citlali_fits(path2fits)
	def make_submaps(self,centerofbox,boxsize):
		self.submaps = {}
		self.original_maps = self.maps.copy()
		box = np.deg2rad(np.array([[centerofbox[1]-boxsize/2.,centerofbox[0]+boxsize/2.],[centerofbox[1]+boxsize/2.,centerofbox[0]-boxsize/2.]]))
		for i in self.maps:
			self.maps[i] = enmap.submap(self.maps[i],box)
			self.submaps[i] = enmap.submap(self.maps[i],box)
	def generate_masks(self,mask_size,centerofmask = None,apod = None):
		self.masks = {}
		for i in self.maps:
			self.masks[i] = make_mask_enmap(self.maps[i],mask_size/2.,centervals = centerofmask,apod_width = apod)


class MinkasiMaps:
	def __init__(self):
		self.maps = {}
	def add_map(self,path2fits,map_name):
		self.maps[map_name] = enmaps_from_fits(path2fits)

	def make_submaps(self,centerofbox,boxsize):
		self.submaps = {}
		self.original_maps = self.maps.copy()
		box = np.deg2rad(np.array([[centerofbox[1]-boxsize/2.,centerofbox[0]+boxsize/2.],[centerofbox[1]+boxsize/2.,centerofbox[0]-boxsize/2.]]))
		for i in self.maps:
			self.maps[i] = enmap.submap(self.maps[i],box)
			self.submaps[i] = enmap.submap(self.maps[i],box)
	def generate_masks(self,mask_size,centerofmask = None,apod = None):
		self.masks = {}
		for i in self.maps:
			self.masks[i] = make_mask_enmap(self.maps[i],mask_size/2.,centervals = centerofmask,apod_width = apod)


class SimuInputMaps:
	def __init__(self,path2fits):
		self.maps = {}
		tmpfits = fits.open(path2fits)
		self.maps['a1100'] = enmap.enmap(tmpfits[1].data,wcs=WCS(header=tmpfits[1].header))
		self.maps['a1400'] = enmap.enmap(tmpfits[4].data,wcs=WCS(header=tmpfits[4].header))
		self.maps['a2000'] = enmap.enmap(tmpfits[7].data,wcs=WCS(header=tmpfits[7].header))
		tmpfits.close()
	def convert_fromMJyperSr_tomJyperBeam(self,a2000_fwhm=10.,a1400_fwhm=6.,a1100_fwhm=5.):
		beam_fwhm_a2000 = a2000_fwhm*u.arcsec
		beam_fwhm_a1400 = a1400_fwhm*u.arcsec
		beam_fwhm_a1100 = a1100_fwhm*u.arcsec
		fwhm_to_sigma = 1. / (8 * np.log(2))**0.5
		beam_sigma_a2000 = beam_fwhm_a2000 * fwhm_to_sigma
		beam_sigma_a1400 = beam_fwhm_a1400 * fwhm_to_sigma
		beam_sigma_a1100 = beam_fwhm_a1100 * fwhm_to_sigma
		omega_B_a2000 = 2 * np.pi * beam_sigma_a2000**2
		omega_B_a1400 = 2 * np.pi * beam_sigma_a1400**2
		omega_B_a1100 = 2 * np.pi * beam_sigma_a1100**2
		conversionfactor_a2000 = (1.*u.MJy/u.sr).to(1.*u.mJy/omega_B_a2000)
		conversionfactor_a1400 = (1.*u.MJy/u.sr).to(1.*u.mJy/omega_B_a1400)
		conversionfactor_a1100 = (1.*u.MJy/u.sr).to(1.*u.mJy/omega_B_a1100)
		self.original_maps = {}
		self.original_maps = self.maps.copy()
		self.maps['a2000'] = self.maps['a2000']*conversionfactor_a2000.value
		self.maps['a1400'] = self.maps['a1400']*conversionfactor_a1400.value
		self.maps['a1100'] = self.maps['a1100']*conversionfactor_a1100.value

	def make_submaps(self,centerofbox,boxsize):
		self.submaps = {}
		self.original_maps = self.maps.copy()
		box = np.deg2rad(np.array([[centerofbox[1]-boxsize/2.,centerofbox[0]+boxsize/2.],[centerofbox[1]+boxsize/2.,centerofbox[0]-boxsize/2.]]))
		for i in self.maps:
			self.maps[i] = enmap.submap(self.maps[i],box)
			self.submaps[i] = enmap.submap(self.maps[i],box)

