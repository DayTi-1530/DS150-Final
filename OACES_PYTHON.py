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
