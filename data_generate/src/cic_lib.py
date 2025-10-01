from nbodykit.lab import ArrayCatalog
import os,sys
import numpy as np

def nbodykit_cic(pos_xyz,weight=None,
                 BoxSize=[1200,1200,1200],
                 Nmesh=[512,512,512],):
    
    if type(weight)==type(None):
        cat_data  = ArrayCatalog( {'Position': pos_xyz} )
        mesh_data = cat_data.to_mesh(BoxSize=BoxSize, Nmesh=Nmesh,
                            resampler='cic', position='Position',compensated=False).compute(mode='real')
    else:
        cat_data  = ArrayCatalog( {'Position': pos_xyz,'value':weight} )
        mesh_data = cat_data.to_mesh(BoxSize=BoxSize, Nmesh=Nmesh,
                            resampler='cic', position='Position',compensated=False,value='value').compute(mode='real')
    #print('mesh_data["num_per_cell"]: ',mesh_data["num_per_cell"])
    return mesh_data.value

def pylians3_cic(pos_xyz,weight=None,
                 BoxSize=[1200,1200,1200],
                 Nmesh=[512,512,512],):
    import MAS_library as MASL

    # density field parameters
    BoxSize = BoxSize[0] #Mpc/h ; size of box
    MAS     = 'CIC'  #mass-assigment scheme
    verbose = True   #print information on progress
    # particle positions in 3D

    # define 3D density field
    row_field = np.zeros(Nmesh, dtype=np.float32)
    pos_xyz=pos_xyz.astype(np.float32)

    print("pos_xyz: ",pos_xyz.shape)
    if type(weight)==type(None):
        # construct 3D density field
        MASL.MA(pos_xyz, row_field, BoxSize, MAS, verbose=verbose)
    else:
        weight = weight.astype(np.float32) #Msun/h
        MASL.MA(pos_xyz, row_field, BoxSize, MAS,W=weight, verbose=verbose)
    # at this point, delta contains the effective gas mass in each voxel
    # now compute overdensity and density constrast
    print('at pylians,row_field.mean():,row_field.std(): ',row_field.mean(),row_field.std())
    return row_field/row_field.mean()