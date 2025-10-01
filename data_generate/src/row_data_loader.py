import os,sys
import numpy as np
from nbodykit.lab import ArrayCatalog
import h5py
import pandas as pd
import sys
sys.path.append('src')
from jing_io import read_Pos


def Hofz(z, omega_m=0.268, w=-1.0, h=0.13459295):
    H0      = 100*h             # (km/s) / Mpc
    omega_l = 1.0-omega_m
    # return: (km/s) / Mpc
    return H0*np.sqrt(omega_m*(1.0+z)**3.0+omega_l*(1.0+z)**(3.0*(1+w)))


def comov_r(redshift, omega_m=0.268, w=-1.0, h=0.13459295):
    
    speed_of_light = 299792.458   #  km/s
    result, err = quad(lambda z: 1.0/(Hofz(z, omega_m, w, h)), 0, redshift)
    # return: Mpc/h
    return speed_of_light*result*h

def Hz(om=0.268,z=0):
    return 100*np.sqrt(om*(1+z)**3+1-om)

def CosmicGrowth_row_data_halo():
    snap_path = '/Raid6/2b/cosmicGrowth/8411/'
    snap_name = 'halo.h5.014'
    real_space = h5py.File(snap_path+snap_name, 'r')
    z_snap = 1/real_space['Cosmology']['ScaleFactor'][0]-1
    Pos  = real_space['Subhalos']['ComovingMostBoundPosition'] / 1000  # unit: kpc/h        --> Mpc/h
    Vel  = real_space['Subhalos']['PhysicalMostBoundVelocity']         # unit: km/s
    Mass = real_space['Subhalos']['LastMaxMass']*1e10                 # unit: 1e10*M_sun/h --> M_sun/h
    data=np.column_stack((Pos,Vel,Mass))
    Subhalos_catalog=pd.DataFrame(data,columns=['Pos_X','Pos_Y','Pos_Z','Vel_X','Vel_Y','Vel_Z','Mass'])

    Vel_z=Subhalos_catalog['Vel_Z']
    c=3e5
    om=0.268
    z_snap=0.5911
    delta_r_RSD=((1+z_snap)*Vel_z/c*c)/Hz(om=om,z=z_snap)
    Subhalos_catalog['Pos_Z_RSD']=Subhalos_catalog['Pos_Z']+delta_r_RSD
    Subhalos_catalog.sort_values(by="Mass" , inplace=True, ascending=False)
    Subhalos_catalog.reset_index(drop=True,inplace=True)
    return Subhalos_catalog

def CosmicGrowth_row_data_particle():
    filename = '/Raid6/2b/cosmicGrowth/8411/pos8411.0748'
    X_Y_Z = read_Pos(filename)
    filename_vel = '/Raid6/2b/cosmicGrowth/8411/vel8411.0748'
    X_Y_Z_vel = read_Pos(filename_vel)
    vel_unit=4657726.814554688
    return {'pos_xyz':X_Y_Z*1200,'vel_xyz':X_Y_Z_vel*vel_unit}