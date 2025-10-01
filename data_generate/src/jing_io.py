# Contact: zhoushuren@sjtu.edu.cn
# 
# A Python code to read the simulation data in the path: /home/cossim/CosmicGrowth/*/*/
# Position data of: files: 6145, 6610, 6611, 6612, 6620, 8411, 8511, 9001, 9101
# 
# Note ::
# Every time Fortran write a record, there are 4 bytes in front of and behind the written data, totally 8 bytes.
# What this code do is to read each record, and skip the redundant bytes.
# For the first snapshot, there is a header file, with structure:
#     redundant 4 bytes
#     + i8, 8*2 bytes ( np, ips )
#     + f4, 4*6 bytes ( ztp, omgt, lbdt, boxsize, xscale, vscale )
#     + redundant 4 bytes
# The rest of them is the record of particle data (f4), order by (x0, y0, z0, x1, y1, z1, x2, y2, z2, ... )



import numpy as np
from typing import *


def byte_split_index( filename, is_header = False ):
    loc_byte_list = []
    if is_header:
        head_offset = 48   # 4 + 8*2 + 4*6 + 4
        # If the header file size is modified, this value should be modified.
    else:
        head_offset = 0
    byte_split = 536870911
    delta = 4
    for i2 in range(4):
        for i1 in range(4):
            for i0 in range(4):
                i = i2 *4**2 + i1 *4 + i0
                offset = 4*byte_split*i + 4*i - delta
                delta = delta+4 if i0==0 else delta
                offset = offset if offset > 0 else 0
                offset = offset+head_offset
                iread = np.fromfile( filename, offset=offset, count=6, dtype=np.dtype('f') )
                ind_read = np.where( (iread<1e-10) | (iread>1.01) ) [0]
                if len(ind_read):
                    loc_byte_list.append( offset )
    loc_byte_list[0] -= 4
    return loc_byte_list


def read_Pos( files, if_stack=True ):
    '''
    method for reading the data of SnapshotFormat: jing
        read_Pos( files, if_stack=True ):
    note::
        This function depends on how the fortran write to the binary file. Once the fortran code which 
        writes the file is modified, this function should be modified too.
    
    Parameters
    ----------
    files : string or list. 
            string if there is single file for a snapshot, it should include the header file.
            list if there are multi-file for a snapshot, and the first file should include the header file.
    if_stack : bool.
            True if stack the multi-file in a ndarray with shape (Np, 3)
            False if returen the list(np.array)
    Returns
    -------
    snapshot : Position data normalized to rnage(0, 1) , in form of Ndarray or List(ndarray)
    '''
    
    if isinstance(files, str):
        files = [files]
    elif isinstance(files, list):
        pass
    else:
        raise ValueError("files should be path string or path list")
    
    DataList = []
    for ifile, filename in enumerate(files):
        if ifile==0:
            is_header = True
        else:
            is_header = False
        loc_byte_list = byte_split_index( filename, is_header )
        data_list = []
        last_one = False
        for iread in range(len(loc_byte_list)):
            offset = loc_byte_list[iread] + 8
            if iread+1 == len(loc_byte_list):
                last_one = True
            if last_one:
                counts = -1
            else:
                counts = int( (loc_byte_list[iread+1]-loc_byte_list[iread]-8)/4 )
            temp = np.fromfile( filename, offset=offset, count=counts, dtype=np.dtype('f4') )
            temp = temp[:-1] if last_one else temp
            data_list.append( temp )
        data_stack = np.hstack( data_list )
        DataList.append( data_stack.reshape(-1, 3) )
        print( "read file: "+filename+" done ... " )
    if if_stack:
        print("stacking ... ")
        return np.vstack( DataList )
    else:
        return DataList


def read_Pos_rand( files:str, randrate:float=0.001 ):
    '''
    see read_Pos.
        return a random choice sample of snapshot data
    '''
    data_list = read_Pos( files, if_stack=False )
    shape0 = data_list[0].shape[0]
    shape1 = int( randrate* shape0 *1.01 )
    ndata = len(data_list)
    # DO NOT use the function 'numpy.random.choice' with option replace=False. This method fails when 'a' is large
    # 'numpy.random.choice' + 'np.unique' work well
    index_rand = np.random.choice( shape0, shape1, replace=True )
    index_rand = np.unique( index_rand )
    shape1 = index_rand.shape[0]
    print( "random choice, particle number: %1.0f -> %1.0f "%( shape0*ndata, shape1*ndata ) )
    data_stack = np.zeros((shape1*ndata, 3))
    for idata in range(ndata):
        data_stack[ idata*shape1 : (idata+1)*shape1 ] = data_list[idata][index_rand]
    return np.vstack( data_stack )


def read_header( filename:str ):
    '''
        return the header file
    '''
    npp,ips, = np.fromfile( filename, offset=4, count=2, dtype=np.dtype('i8') )
    [ ztp, omgt, lbdt, boxsize, xscale, vscale ] = np.fromfile( filename, offset=4+8*2, count=6, dtype=np.dtype('f4') )
    return { "Np":npp, "nstepf":ips, 
            "redshift":ztp, "Omega_m":omgt, "Omega_l":lbdt, 
            "boxsize":boxsize, "xscale":xscale, "vscale":vscale }


'''
# usage:
data = read_Pos( [ '/home/cossim/CosmicGrowth/6620/simu/pos6620.5000.01', 
                  '/home/cossim/CosmicGrowth/6620/simu/pos6620.5000.02', 
                  '/home/cossim/CosmicGrowth/6620/simu/pos6620.5000.03', 
                  '/home/cossim/CosmicGrowth/6620/simu/pos6620.5000.04', ] )
data = read_Pos_rand([ '/home/cossim/CosmicGrowth/6620/simu/pos6620.3169.01', 
                    '/home/cossim/CosmicGrowth/6620/simu/pos6620.3169.02', 
                    '/home/cossim/CosmicGrowth/6620/simu/pos6620.3169.03', 
                    '/home/cossim/CosmicGrowth/6620/simu/pos6620.3169.04', ] ,randrate=0.001)
np.save('ptc6620.3169_0.001.npy',data)                  

data = read_Pos_rand('/home/cossim/CosmicGrowth/8411/simu/pos8411.0748',randrate=0.001)
np.save('ptc8411.0748_0.001.npy',data)'''
#print(read_header('/home/cossim/CosmicGrowth/9001/simu/pos9001.0748'))
