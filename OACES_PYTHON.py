# Tim Day, Todd O'Connor
# Conversion of OACES data analysis code from MATLAB to Python

# Import Libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve

# Import
aux = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Data/2026-10-26-003-FullNO2-aux.txt', sep='\t', header=None)
spec = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Data/2026-10-26-003-FullNO2-spec.txt', sep='\t', header=None)

# Timezone Correction
epochOffset = 2082844800
Time = aux.iloc[1:, 0].astype(float).to_numpy()
unixSeconds = Time - epochOffset
Time = pd.to_datetime(unixSeconds, unit='s', utc=True)

# Creating second arrays to make one second data
Seconds_True = ( Time.second.to_numpy() + Time.microsecond.to_numpy() / 1e6)

SecondsRounded = np.round(Seconds_True)

T = np.arange(1, 61)
T60 = int(np.floor(len(Seconds_True) / 60 + 0.5)) + 3
T2 = np.tile(T, T60)
T4 = np.repeat(np.arange(T60) * 60, 60)
T5 = T2 + T4

Tindex1 = SecondsRounded[0]
Tindex2 = SecondsRounded[-1]

Sindex1 = np.where(T2 == Tindex1)[0][0]
Sindex2 = np.where(T2 == Tindex2)[0][-1]

T5Cut = T5[Sindex1:Sindex2 + 1]
Sf = np.diff(Seconds_True)
Sf2 = np.where(Sf < 0)[0]

SecondsR = SecondsRounded.copy()
for i in Sf2:
    SecondsR[i + 1:] += 60
SecondsR = np.round(SecondsR).astype(int)

# Interpolate spectral data to one second
SpecOriginal = spec.iloc[:, 1:].to_numpy(dtype=float)
f = interp1d(SecondsR, SpecOriginal, axis=0, kind='linear', bounds_error=False, fill_value=np.nan)
specTA=f(T5Cut)
specTA = np.column_stack((T5Cut, specTA))

# Interpolate state numbers to one second
AuxOriginal = aux.iloc[1:, 1:].to_numpy(dtype=float)
f_aux = interp1d(SecondsR, AuxOriginal, axis=0, kind='linear', bounds_error=False, fill_value=np.nan)
AuxTA = f_aux(T5Cut)
# Density 
Cavity_P=AuxTA[:,10]
Cavity_T=AuxTA[:,10]
Density=(Cavity_P/1000)/(Cavity_T+273.15)/83.1446261815324*(6.02214076*(10**23))

#Wavelength
pixelarray=np.arange(1, 2049)
wavelength = 320.9 + (0.118184*(pixelarray)) + (-9.76853*(10**(-6)) *(pixelarray**2))
wavenumber = 1./(wavelength*(10**(-7)))

# Index air types
Current=AuxTA[:,0]
DBindex = np.where(Current == 311)[0]
Sampleindex = np.where(Current == 1)[0]
Heindex = np.where(Current == 211)[0]
ZAindex = np.where(Current == 201)[0]

# Average Density For Different Air
DarkDensity = np.mean(Density[DBindex], axis=0)
HeDensity = np.mean(Density[Heindex], axis=0)
ZADensity = np.mean(Density[ZAindex], axis=0)
SampleDensity = np.mean(Density[Sampleindex], axis=0)

# Calculate Cross Sections
CrossDensity = 2.546899 * (10**19)
CrossDensity2 = 2.68678 * (10**19)

Hen = ((2283 + ((1.8102 * (10**13)) / ((1.5342 * (10**10)) - (wavenumber**2))))+ (10**8)) / (10**8)
HeCross = (((24 * (np.pi**3)) * (wavenumber**4)) / (CrossDensity**2)) * (((Hen**2 - 1) / (Hen**2 + 2))**2)

N2n = ((5677.465 + ((318.81874 * (10**12)) / ((14.4 * (10**9)) - (wavenumber**2))))+ (10**8)) / (10**8)
N2k = 1.034 + ((3.17 * (10**-12)) * wavenumber)
N2Cross = ((((24 * (np.pi**3)) * (wavenumber**4)) / (CrossDensity**2)) * (((N2n**2 - 1) / (N2n**2 + 2))**2)) * N2k

O2n = ((20564.8 + ((2.480899 * (10**13)) / ((4.09 * (10**9)) - (wavenumber**2))))+ (10**8)) / (10**8)
O2k = (1.09+ (1.385 * (10**-11) * (wavenumber**2))+ (1.448 * (10**-20) * (wavenumber**4)))
O2Cross = ((((24 * (np.pi**3)) * (wavenumber**4)) / (CrossDensity2**2)) * (((O2n**2 - 1) / (O2n**2 + 2))**2)) * O2k


Arn = (6432.135+ ((286.06021 * (10**12)) / ((14.4 * (10**9)) - (wavenumber**2)))+ (10**8)) / (10**8)
ArCross = (((24 * (np.pi**3) * (wavenumber**4)) / (CrossDensity**2))* (((Arn**2 - 1) / (Arn**2 + 2))**2))

ZACross = (0.7809 * N2Cross) + (0.2095 * O2Cross) + (0.0093 * ArCross)

SampleCross = ZACross

# Correction factor
intercept=1.02142
coef1=-7.89628e-6
coef2=8.11334e-10
coef3=-4.4426e-14
coef4=1.3976e-18
coef5=-2.55021e-23
coef6=2.50441e-28
coef7=-1.02086e-33
Counts = specTA[:, 1:]
CorrectionFactor = (intercept+ (coef1 * Counts)+ (coef2 * (Counts**2))+ (coef3 * (Counts**3))+ (coef4 * (Counts**4))+ (coef5 * (Counts**5))+ (coef6 * (Counts**6)) + (coef7 * (Counts**7)))

TrueCounts = Counts / CorrectionFactor

# Split average and subtract dark counts counts
DarkCounts = np.mean(TrueCounts[DBindex, :], axis=0)
HeCounts = np.mean(TrueCounts[Heindex, :], axis=0)
ZACounts = np.mean(TrueCounts[ZAindex,:],axis=0)
ZeroCounts = TrueCounts - DarkCounts
ZeroHeCounts = HeCounts - DarkCounts
ZeroZACounts = ZACounts - DarkCounts

# Calculate Reflectivity
ZAScat=ZACross*ZADensity;
HeScat=HeCross*HeDensity;
Length=22
Reflectivity= 1-(Length*((((ZeroZACounts/ZeroHeCounts)*ZAScat)-HeScat)/(1-(ZeroZACounts/ZeroHeCounts))))

# Calculating Absorption
SampleScat = SampleCross*SampleDensity
DeltaScat = ZAScat-SampleScat
SampleCounts = ZeroCounts[Sampleindex]
Absorption = ((((1 - Reflectivity) / Length) + ZACross) * ((ZeroZACounts / SampleCounts) - 1)) + DeltaScat

# Import the literature cross
NO2Cross = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Spectra/NO2_Vandaele(1998)_294K_238-667nm.txt', sep='\t', header=None)
CHOCHOCross = CHOCHOCross = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Spectra/CHOCHO_Volkamer(2005)_296K_250.031-526.168nm(0.001nm).txt',sep=r'\s+',header=None,dtype=float)
H2OCross = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Spectra/H2O_Coheur(2002)_290K_396-755nm(line intensities).txt', sep='\t', header=None)
IOCross = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Spectra/IO_Spietz(2005)_298K_418.97-597.77nm(1.3nm,vac).txt', sep='\t', header=None)
O4Cross = pd.read_csv('/data/users/daytm1530/my_ds150/FinalProject/Spectra/O4_Hermans(2011)_298K_335.59-666.63nm.txt', sep='\t', header=None)

# Convolve the literature cross sections
FWHM_nm = 2.0

#NO2 literature wavelength grid
NO2spacing = np.mean(np.diff(NO2Cross.iloc[:, 0]))
NO2FWHMpix = FWHM_nm / NO2spacing
NO2sigma = NO2FWHMpix / (2 * np.sqrt(2 * np.log(2)))

NO2halfWidth = int(np.ceil(5 * NO2sigma))
xNO2 = np.arange(-NO2halfWidth, NO2halfWidth + 1)
gaussNO2 = np.exp(-(xNO2**2) / (2 * NO2sigma**2))
gaussNO2 = gaussNO2 / np.sum(gaussNO2)

ConNO2 = np.convolve(NO2Cross.iloc[:, 1], gaussNO2, mode='same')

interp_func = interp1d(NO2Cross.iloc[:, 0], ConNO2,kind='linear', bounds_error=False, fill_value=np.nan)
ConNO2Int = interp_func(wavelength)

#H2O
H2Ospacing = np.mean(np.diff(H2OCross.iloc[:, 0]))
H2OFWHMpix = FWHM_nm / H2Ospacing
H2Osigma = H2OFWHMpix / (2 * np.sqrt(2 * np.log(2)))

H2OhalfWidth = int(np.ceil(5 * H2Osigma))
xH2O = np.arange(-H2OhalfWidth, H2OhalfWidth + 1)
gaussH2O = np.exp(-(xH2O**2) / (2 * H2Osigma**2))
gaussH2O = gaussH2O / np.sum(gaussH2O)

ConH2O = np.convolve(H2OCross.iloc[:, 1], gaussH2O, mode='same')

interp_func = interp1d(H2OCross.iloc[:, 0],ConH2O,kind='linear',bounds_error=False,fill_value=np.nan)
ConH2OInt = interp_func(wavelength)

# CHOCHO
# Keep only rows with finite wavelength and cross-section values
valid = (np.isfinite(CHOCHOCross.iloc[:, 0]) & np.isfinite(CHOCHOCross.iloc[:, 1]))

CHOCHOdata = CHOCHOCross.loc[valid, :].copy()

# Remove duplicate wavelength values (keep first occurrence)
CHOCHOdata = CHOCHOdata.drop_duplicates(subset=CHOCHOdata.columns[0], keep='first')

CHOCHOspacing = np.median(np.diff(CHOCHOdata.iloc[:, 0]))
CHOCHOFWHMpix = FWHM_nm / CHOCHOspacing
CHOCHOsigma = CHOCHOFWHMpix / (2 * np.sqrt(2 * np.log(2)))

CHOCHOhalfWidth = int(np.ceil(5 * CHOCHOsigma))
xCHOCHO = np.arange(-CHOCHOhalfWidth, CHOCHOhalfWidth + 1)
gaussCHOCHO = np.exp(-(xCHOCHO**2) / (2 * CHOCHOsigma**2))
gaussCHOCHO = gaussCHOCHO / np.sum(gaussCHOCHO)

ConCHOCHO = np.convolve(CHOCHOdata.iloc[:, 1],gaussCHOCHO,mode='same')

interp_func = interp1d(CHOCHOdata.iloc[:, 0],ConCHOCHO,kind='linear',bounds_error=False,fill_value=np.nan)
ConCHOCHOInt = interp_func(wavelength)

# IO
IOspacing = np.mean(np.diff(IOCross.iloc[:, 0]))
IOFWHMpix = FWHM_nm / IOspacing
IOsigma = IOFWHMpix / (2 * np.sqrt(2 * np.log(2)))

IOhalfWidth = int(np.ceil(5 * IOsigma))
xIO = np.arange(-IOhalfWidth, IOhalfWidth + 1)
gaussIO = np.exp(-(xIO**2) / (2 * IOsigma**2))
gaussIO = gaussIO / np.sum(gaussIO)

ConIO = np.convolve(IOCross.iloc[:, 1], gaussIO, mode='same')

interp_func = interp1d(IOCross.iloc[:, 0],ConIO,kind='linear',bounds_error=False,fill_value=np.nan)
ConIOInt = interp_func(wavelength)


# O4
O4spacing = np.mean(np.diff(O4Cross.iloc[:, 0]))
O4FWHMpix = FWHM_nm / O4spacing
O4sigma = O4FWHMpix / (2 * np.sqrt(2 * np.log(2)))

O4halfWidth = int(np.ceil(5 * O4sigma))
xO4 = np.arange(-O4halfWidth, O4halfWidth + 1)
gaussO4 = np.exp(-(xO4**2) / (2 * O4sigma**2))
gaussO4 = gaussO4 / np.sum(gaussO4)

ConO4 = np.convolve(O4Cross.iloc[:, 1], gaussO4, mode='same')

interp_func = interp1d(O4Cross.iloc[:, 0],ConO4,kind='linear',bounds_error=False,fill_value=np.nan)
ConO4Int = interp_func(wavelength)

#Part 9 Linear Alegebra

GoodAbsorption = np.array(Absorption[:,1121:1444])
S = GoodAbsorption.T

#Orient arrays
NO2 = np.array(ConNO2Int[1121:1444])
H2O = np.array(ConH2OInt[1121:1444])
CHOCHO = np.array(ConCHOCHOInt[1121:1444])
IO = np.array(ConIOInt[1121:1444])
O4 = np.array(ConO4Int[1121:1444])

#Polynomial
n = np.linspace(-1, 1, 323)
poly = np.column_stack((np.ones(323),n,n**2,n**3,n**4))

#Make matrix
X = np.column_stack((NO2, H2O, CHOCHO, IO, O4, poly))
X = X
# Scale columns
columnScale = np.linalg.norm(X, axis=0)
columnScale[columnScale == 0] = 1
Xscaled = (X / columnScale)

#Fit the spectra
Bscaled = np.linalg.lstsq(Xscaled, S, rcond=None)[0]
B = Bscaled / columnScale[:, np.newaxis]

# Extract coefficients
NO2Coeff = B[0, :]
H2OCoeff = B[1, :]
CHOCHOCoeff = B[2, :]
IOCoeff = B[3, :]
O4Coeff = B[4, :]
BaselineCoeff = B[5:, :]

# print(X.shape)
# print(B.shape)

# Reconstruct fit
Sfit = X @ B
BaselineFit = poly @ BaselineCoeff

# Convert to ppb
B=B.T
Conc=B
Conc=Conc/SampleDensity
Conc=Conc*(10**9)

# Ploting
fig, ax = plt.subplots()
ax.plot(wavelength[1122:1444], Reflectivity[1122:1444])
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Reflectivity')
ax.set_title('Reflectivity of Pure NO_2')
plt.show()

fig, ax = plt.subplots()
ax.plot(T5Cut,Counts[:,1350])
ax.set_xlabel('Time (s)')
ax.set_ylabel('Counts');
ax.set_title('Counts at pixel 1350')
plt.show()

fig, ax = plt.subplots()
ax.plot(T5Cut[Sampleindex[0]-1:Sampleindex[-1]],Conc[:,0])
ax.set_xlabel('Time (s)')
ax.set_ylabel('NO_2 (ppb)')
ax.set_yticks([0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80])
ax.set_title('Concentration of NO_2')
plt.show()

# Polynomial Fitting
def plot_spectral_fit(w1, w2):

    # Wavelength range
    s = (w1-w2)+1
    mid = int(s/2)
    pixelRange = list(range(w1, w2))
    waveRange = wavelength[pixelRange]
    print(len(waveRange))
    nPixels = len(pixelRange)
    Measured = GoodAbsorption[s,:]

    # Polynomial baseline
    PolyFit = BaselineFit[:,s]

    # Individual fitted components
    NO2Fit = X[:,1] * B[s,1]
    H2OFit = X[:,2] * B[s,1]
    CHOCHOFit = X[:,3] * B[s,1]
    IOFit = X[:,4] * B[s,1]
    O4Fit = X[:,5] * B[s,1]
    # Create figure
    fig, axes = plt.subplots(4, 2,figsize=(13.5, 6.5),facecolor='white')

    fig.subplots_adjust(hspace=0.4,wspace=0.25)

    # Top left: Measured spectrum and complete fit (spectrum 415)
    ax = axes[0,0]
    ax.plot(waveRange, GoodAbsorption[mid,:],'k-', linewidth=1.2)
    ax.plot(waveRange, Sfit[:, mid], 'r-', linewidth=1.2)
    ax.set_title('Total Spectrum')
    ax.set_ylabel('Extinction')
    ax.legend(['Measured', 'Fitted'])
    ax.grid(True)

    # Top right: Residual (spectrum 323)
    ax = axes[0, 1]
    ax.plot(waveRange, Measured - Sfit[:, mid],'r-', linewidth=1.2)
    ax.axhline(0, color='k', linestyle='-')
    ax.set_title('Residual')
    ax.set_ylabel('Extinction')
    ax.grid(True)

    # Second row left: CHOCHO
    ax = axes[1, 0]
    ax.plot(waveRange, CHOCHOFit,'b-', linewidth=1.2)
    ax.set_title('CHOCHO')
    ax.set_ylabel('Extinction')
    ax.grid(True)

    # Second row right: H2O
    ax = axes[1, 1]
    ax.plot(waveRange, H2OFit,'b-', linewidth=1.2)
    ax.set_title('H2O')
    ax.set_ylabel('Extinction')
    ax.grid(True)

    # Third row left: IO
    ax = axes[2, 0]
    ax.plot(waveRange, IOFit,'b-', linewidth=1.2)
    ax.set_title('IO')
    ax.set_ylabel('Extinction')
    ax.grid(True)

    # Third row right: NO2
    ax = axes[2, 1]
    ax.plot(waveRange, NO2Fit,'b-', linewidth=1.2)
    ax.set_title('NO2')
    ax.set_ylabel('Extinction')
    ax.grid(True)

    # Bottom left: O4
    ax = axes[3, 0]
    ax.plot(waveRange, O4Fit,'b-', linewidth=1.2)
    ax.set_title('O4')
    ax.set_ylabel('Extinction')
    ax.set_xlabel('Wavelength (nm)')
    ax.grid(True)

    # Bottom right: Polynomial baseline
    ax = axes[3, 1]
    ax.plot(waveRange, PolyFit,'b-', linewidth=1.2)
    ax.set_title('Polynomial Baseline')
    ax.set_ylabel('Extinction')
    ax.set_xlabel('Wavelength (nm)')
    ax.grid(True)

    # Format axes
    for ax in axes.flat:
        ax.set_xlim([np.min(waveRange), np.max(waveRange)])
        ax.tick_params(axis='both', labelsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.show()
plot_spectral_fit(1121,1444)