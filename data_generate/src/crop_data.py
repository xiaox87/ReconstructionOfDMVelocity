import os
import numpy as np
import time

def create_index(index,one_dim_split_subbox_num):
    return_arr=[]
    index_local=index
    for i in range(3):
        return_arr.append(index_local%one_dim_split_subbox_num[i])
        index_local=int(index_local/one_dim_split_subbox_num[i])
    
    return return_arr


def crop_data(root_data_path='/mnt/xiaodong/1/xiaoxu/xiaoxu/CosmicGrowth_xiaoxu_validate_mass.npy',
            one_dim_split_subbox_num=[8,8,8],
            gmin=[0,0,0],
            gmax=[512,512,512],
            global_max_index=int(8*8*8),debug=True):

        new_root_path=root_data_path.replace('.npy',str(global_max_index)+os.sep)
        this_data=np.load(root_data_path)
        if not os.path.exists(new_root_path):
            os.makedirs(new_root_path)
        if debug:
            print('root_data_path: ',root_data_path)
        for index in range(global_max_index):

            this_save_path=new_root_path+str(index)+'.npy'
            #if debug:
            #    print('this_save_path: ',this_save_path)
            #if os.path.exists(this_save_path):
            #    continue
            
            index_arr=create_index(index,one_dim_split_subbox_num=one_dim_split_subbox_num)
            min_loc,max_loc=np.zeros(3),np.zeros(3)

            for i_loc in range(3):
                min_loc[i_loc]=(gmax[i_loc]-gmin[i_loc])*(index_arr[i_loc])*(1/one_dim_split_subbox_num[i_loc])+gmin[i_loc]
                max_loc[i_loc]=(gmax[i_loc]-gmin[i_loc])*(index_arr[i_loc]+1)*(1/one_dim_split_subbox_num[i_loc])+gmin[i_loc]

                min_loc[i_loc]=int(min_loc[i_loc])
                max_loc[i_loc]=int(max_loc[i_loc])
            
            #print('min_loc: ',min_loc)
            #print('max_loc: ',max_loc)        
            
            min_loc=np.int32(min_loc)
            max_loc=np.int32(max_loc)

            mi,ma=min_loc,max_loc
            #print('min: ',mi)
            #print('max: ',ma)
            if debug:
                print('crop_data min: ',mi)
                print('crop_data max: ',ma)

                print('index: ',index)
                print('this_save_path: ',this_save_path)
            #time.sleep(0.15)
            this_save_data=this_data[mi[0]:ma[0],mi[1]:ma[1],mi[2]:ma[2]]
            np.save(this_save_path,this_save_data)

def crop_data_validate(root_data_path='/mnt/xiaodong/1/xiaoxu/xiaoxu/CosmicGrowth_xiaoxu_validate_mass.npy',
            one_dim_split_subbox_num=[5,5,5],
            gmin=[0,0,0],
            gmax=[512,512,512],
            global_max_index=int(5*5*5),crop_size=256,debug=False):

        new_root_path=root_data_path.replace('.npy',str(global_max_index)+os.sep)
        new_root_path=new_root_path.replace('nbodykit','validate').replace('pylians','validate')
        this_data=np.load(root_data_path)
        if not os.path.exists(new_root_path):
            os.makedirs(new_root_path)
        if debug:
            print('root_data_path: ',root_data_path)
        for index in range(global_max_index):

            this_save_path=new_root_path+str(index)+'.npy'
            #if debug:
            #    print('this_save_path: ',this_save_path)
            #if os.path.exists(this_save_path):
            #    continue
            
            index_arr=create_index(index,one_dim_split_subbox_num=one_dim_split_subbox_num)
            min_loc,max_loc=np.zeros(3),np.zeros(3)

            for i_loc in range(3):
                min_loc[i_loc]=((gmax[i_loc]-gmin[i_loc]-crop_size)/(one_dim_split_subbox_num[i_loc]-1))*(index_arr[i_loc])+gmin[i_loc]
                max_loc[i_loc]=min_loc[i_loc]+crop_size

                min_loc[i_loc]=int(min_loc[i_loc])
                max_loc[i_loc]=int(max_loc[i_loc])


            print('index is %d,min_loc:max_loc is %s:%s'%(index,min_loc,max_loc))    
            
            min_loc=np.int32(min_loc)
            max_loc=np.int32(max_loc)

            mi,ma=min_loc,max_loc

            if debug:

                print('crop_data min: ',mi)
                print('crop_data max: ',ma)

                print('index: ',index)
                print('this_save_path: ',this_save_path)
            this_save_data=this_data[mi[0]:ma[0],mi[1]:ma[1],mi[2]:ma[2]]
            np.save(this_save_path,this_save_data)