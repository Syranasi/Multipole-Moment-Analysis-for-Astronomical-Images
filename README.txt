# Multipole Moment Analysis GUI for Astronomical Images
--------------------------------------------------------

Author: Sujith Ranasinghe & Denis Leahy, University of Calgary  
Date: July 2025  
Version: 1.0  


# Overview
-----------

This Python application provides a specialized Graphical User Interface (GUI) for the morphological analysis of astronomical objects, such as Supernova Remnants (SNRs). By calculating multipole moments and power ratios from FITS images, this tool quantifies the asymmetry and structure of emissions.


# Features
-----------

* Load and visualize FITS astronomical images
* Compute multipole moments using:
	-  Classic polynomial basis
	-  r-weighted Gram–Schmidt orthogonal polynomials
* Circular masking with adjustable radius
* Background subtraction
* Manual point-source removal
* Monte Carlo simulations for uncertainty estimation
* Interactive Tkinter GUI for user-friendly analysis


# Requirements
---------------

Python 3.8+
Required libraries:
	* numpy
	* scipy
	* matplotlib
	* astropy


You can install most dependencies with:
	pip install numpy scipy matplotlib astropy 


# Usage
--------

Run the program from the command line:
	python Multipole_Calculator.py


# Basic Workflow
-----------------

1. Load a FITS image using Load Image
2. Set mask radius and background options
3. Choose the multipole calculation method
4. Remove point sources (Optional)
5. Run the calculation and view results
6. Export or record multipole values for further analysis


# Input
--------

FITS images of astronomical sources (e.g., supernova remnants)


# Output
---------

* Radial and angular multipole moment values
* SNR images
* Multipole power ratios
* Error estimates for the power ratio method from Monte Carlo simulations


# References
-------------

Leahy, D. A., Ranasinghe, S., Hansen, J., et al. 2025, PASP, 137, 6, 064502. doi:10.1088/1538-3873/addb78

Lopez, L. A., Ramirez-Ruiz, E., Huppenkothen, D., et al. 2011, The Astrophysical Journal, 732, 114. doi:10.1088/0004-637X/732/2/114

Ranasinghe, S. & Leahy, D. 2019, Journal of High Energy Physics, Gravitation, and Cosmology, 5, 907-919. doi:10.4236/jhepgc.2019.53046