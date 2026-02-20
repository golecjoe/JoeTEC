import numpy as np
from scipy.integrate import quad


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