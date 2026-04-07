import numpy as np
import matplotlib.pyplot as plt
from pixell import enmap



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

def plot_enmap(tmpmap,plot_vmin = None,plot_vmax = None,save_fig_name = None,cbar_label=None,
	           plot_title=None,xlims=None,ylims=None,cmap='viridis',
	           plot_xlabel='Right Ascension (deg)', plot_ylabel='Declination (deg)'):
	corners_tmp = np.rad2deg(enmap.corners(tmpmap.shape,tmpmap.wcs))
	imextent_tmp = [corners_tmp[0,1],corners_tmp[1,1],corners_tmp[0,0],corners_tmp[1,0]]
	fig=plt.figure(figsize=(8,8))
	im = plt.imshow(tmpmap,extent=imextent_tmp,origin='lower',vmin=plot_vmin,vmax=plot_vmax,cmap=cmap)
	plt.xticks(fontsize=10)
	plt.yticks(fontsize=10)
	plt.xlabel(plot_xlabel)
	plt.ylabel(plot_ylabel)
	plt.title(plot_title)
	plt.xlim(xlims)
	plt.ylim(ylims)
	cbar_ax = fig.add_axes([0.91, 0.15, 0.01, 0.7])
	cbar = fig.colorbar(im, cax=cbar_ax)
	cbar.set_label(label=cbar_label,rotation=270,labelpad=15,fontsize=14)    
	if save_fig_name is not None:
		plt.savefig(save_fig_name,facecolor='white',transparent=False,bbox_inches='tight')
	
	plt.show()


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

