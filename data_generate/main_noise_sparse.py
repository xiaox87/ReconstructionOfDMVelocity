import numpy as np
from src.cic_lib import pylians3_cic,nbodykit_cic
from src.crop_data import crop_data
#from src.crop_data import crop_data_validate as crop_data
from src.row_data_loader import CosmicGrowth_row_data_halo,CosmicGrowth_row_data_particle
import json
import os
import logging

logging.basicConfig(level=logging.INFO,
                    filename='log_main_with_noise_sparse.txt',)
class data_main:

    debug=True

    def __init__(self, config_json_path='config.json',config=None):
        """
            'main_config':
                'load_dmh_dmp_type' in ['dmh_rsd','dmh_norsd','dmp','dmh_xe-x~xe-x']
                'weight_type' in [None,'velocity','momentum','mass']
                'cic_software' in ['nbodykit','pylians']
                'save_path':str (no .npy )
                'apply_crop_data':bool
                'cal_linear_vel':bool
            'cic_config':
                ''
            'crop_config':
                ''
        """
        self.config_json_path = config_json_path
        if type(config)==type(None):
            with open(self.config_json_path) as f:
                self.config = json.load(f)
        else:
            self.config=config

        contain_key=['cic_config','main_config','crop_config']
        for contain_key_one in contain_key:
            assert contain_key_one in self.config.keys(),"config_json_path %s must contain key list of %s,but only contain %s!"%(config_json_path,contain_key,self.config.keys())

    def delta_r(self, dz=0.01, om=0.268, z=0):
        """Helper function to calculate position shift from redshift error"""
        def Hz(om, z):
            return 100 * np.sqrt(om * (1 + z)**3 + (1 - om))
        return dz / Hz(om, z) * 3e5

    def apply_sparse_noise_effects(self, pos, weight=None, sparse_ratio=0.2, add_noise=False):
        """Apply sparse sampling and/or noise to positions before CIC"""
        #changed: New function to handle sparse sampling and noise addition
        
        # Apply sparse sampling
        if sparse_ratio > 0:
            print("apply sparse_ratio: ",sparse_ratio)
            n = len(pos)
            keep_mask = np.random.random(n) > sparse_ratio
            print("before subsampling len(pos) is :",len(pos))
            pos = pos[keep_mask]
            if weight is not None:
                if len(weight.shape) == 1:
                    weight = weight[keep_mask]
                else:
                    weight = weight[keep_mask, :]
            print("after subsampling len(pos) is :",len(pos))
        
        # Apply noise to RSD position
        if add_noise:
            print("apply add_noise: ",add_noise)
            z_snap = 0.5911
            delta_r_std = self.delta_r(0.002*(1+z_snap), om=0.268, z=z_snap)
            print("apply delta_r_std: ",delta_r_std)
            pos[:, 2] += np.random.normal(0, delta_r_std, size=len(pos))
        return pos, weight

    def cic_crop_forward(self):
        print('__________________________now start cic...____________________________________')
        print('now start to load data catalog...')
        """_____________________________load data catalog ..._________________"""
        weight=None
        if self.config['main_config']['weight_type']=='mass':
            assert ('dmh' in self.config['main_config']['load_dmh_dmp_type']),'mass weight must in dmh!'
        if self.config['main_config']['weight_type'] in ['velocity','momentum']:
            assert (self.config['main_config']['load_dmh_dmp_type']=='dmp'),'vel mo weight must in dmp!'   
        if self.config['main_config']['cal_linear_vel']:
            assert (self.config['main_config']['weight_type'] in [None,'mass']),'cal lv in delta!'
        weight_type=self.config['main_config']['weight_type']

        if self.config['main_config']['load_dmh_dmp_type']=='dmh_rsd':
            temp_data=CosmicGrowth_row_data_halo()
            pos=np.array(temp_data[['Pos_X','Pos_Y','Pos_Z_RSD']])
            if weight_type=='mass':
                weight=np.array(temp_data['Mass'])
                print('weight.shape: ',weight.shape)

        elif self.config['main_config']['load_dmh_dmp_type']=='dmh_norsd':
            temp_data=CosmicGrowth_row_data_halo()
            pos=np.array(temp_data[['Pos_X','Pos_Y','Pos_Z']])
            if data_main.debug:
                print('now load CosmicGrowth_row_data_halo without rsd effect...')
            if weight_type=='mass':
                weight=np.array(temp_data['Mass'])

        elif 'dmh_' in self.config['main_config']['load_dmh_dmp_type']:
            temp_data=CosmicGrowth_row_data_halo()
            str_nbar=self.config['main_config']['load_dmh_dmp_type'].replace('dmh_rsd','').replace('dmh_norsd','')
            str_nbar=str_nbar.replace("_sparse_noise","").replace("_noise","").replace("_sparse","")
            nbar_min,nbar_max=float(str_nbar.split('~')[0]),float(str_nbar.split('~')[1])
            Nmin,Nmax=int((1200**3)*nbar_min),int((1200**3)*nbar_max)
            if data_main.debug:
                print('now load CosmicGrowth_row_data_halo with rsd effect...')
                print("nbar_min,nbar_max: ",nbar_min,nbar_max)
                print('range: ',Nmin,Nmax)
            if 'dmh_rsd' in self.config['main_config']['load_dmh_dmp_type']:
                pos=np.array(temp_data[['Pos_X','Pos_Y','Pos_Z_RSD']])[Nmin:Nmax]
            elif 'dmh_norsd' in self.config['main_config']['load_dmh_dmp_type']:
                pos=np.array(temp_data[['Pos_X','Pos_Y','Pos_Z']])[Nmin:Nmax]
            else:
                raise
            if weight_type=='mass':
                weight=np.array(temp_data['Mass'][Nmin:Nmax])
        

        if self.config['main_config']['load_dmh_dmp_type']=='dmp':
            if not self.config['main_config']['skip_mesh_global_cic_data']:
                data_dict=CosmicGrowth_row_data_particle()
                pos=data_dict['pos_xyz']
                if (weight_type=='velocity' or weight_type=='momentum'):
                    assert weight_type=='momentum','plz cal momentum.'
                    weight=data_dict['vel_xyz']
                del data_dict
            else:
                pos=None
                if (weight_type=='velocity' or weight_type=='momentum'):
                    weight=np.array([[0,0],[0,0]])
                else:
                    weight=None
                
        if data_main.debug:
            print('pos.shape: ',pos.shape)
        """_____________________________load data catalog end._________________"""
        
        print('now load data catalog has ending.')

        #changed: Determine if we need to apply sparse/noise effects
        apply_sparse = '_sparse' in self.config['main_config']['load_dmh_dmp_type']
        apply_noise = '_noise' in self.config['main_config']['load_dmh_dmp_type']
        add_noise_sparse_str=''
        if apply_sparse:
            add_noise_sparse_str+='_sparse'
        if apply_noise:
            add_noise_sparse_str+='_noise'
        
        #changed: Apply sparse sampling and/or noise if needed
        if apply_sparse or apply_noise:
            pos, weight = self.apply_sparse_noise_effects(
                pos, 
                weight,
                sparse_ratio=0.2 if apply_sparse else 0,
                add_noise=apply_noise
            )

        if type(weight)==type(None):
            save_path=self.config['main_config']['save_path']+os.sep+self.config['main_config']['load_dmh_dmp_type']+'.npy'
            save_path_folder=os.path.split(save_path)[0]
            if not self.config['main_config']['skip_mesh_global_cic_data']:
                if self.config['main_config']['cic_software']=='nbodykit':
                    mesh_data=nbodykit_cic(pos,**self.config['cic_config'])
                elif self.config['main_config']['cic_software']=='pylians':
                    mesh_data=pylians3_cic(pos,**self.config['cic_config'])
                else:
                    raise 
                if not os.path.exists(save_path_folder):
                    os.makedirs(save_path_folder)
                if data_main.debug:
                    print('self.config: ',self.config)
                    print('save_path: ',save_path)
                    print('mesh_data.mean(),mesh_data.std():',mesh_data.mean(),mesh_data.std())
                np.save(save_path,mesh_data)
            else:   
                print('skip mesh all_data.')
            if self.config['main_config']['apply_crop_data']:
                crop_data(save_path,**self.config['crop_config'])
            if self.config['main_config']['cal_linear_vel']:
                pyfile='py_cic_linear_velocity.py'
                if len(self.config['cic_config']):
                    raise
                command='python %s %s 1200 512 0.59110725  --omega_m 0.268 --input_format binary_npy'%(pyfile,save_path)
                os.system(command)
                for i,axis in enumerate(['x','y','z']):
                    save_lv_path=save_path.replace('.npy','_v%sgrid512.npy'%(axis))
                    if self.config['main_config']['apply_crop_data']:
                        crop_data(save_lv_path,**self.config['crop_config'])
        else:
            weight_type_str='' if weight_type==None else '_'+weight_type
            if len(weight.shape)==2:
                for i,axis in enumerate(['x','y','z']):

                    save_path=self.config['main_config']['save_path']+os.sep+self.config['main_config']['load_dmh_dmp_type']+weight_type_str+'_'+axis+'.npy'
                    save_path_folder=os.path.split(save_path)[0]
                    if not self.config['main_config']['skip_mesh_global_cic_data']:
                        now_weight=weight[:,i]
                        if data_main.debug:
                            print('now_weight.shape: ',now_weight.shape)
                        if not os.path.exists(save_path_folder):
                            os.makedirs(save_path_folder)
                        if self.config['main_config']['cic_software']=='nbodykit':
                            mesh_data=nbodykit_cic(pos,weight=now_weight,**self.config['cic_config'])
                        elif self.config['main_config']['cic_software']=='pylians':
                            mesh_data=pylians3_cic(pos,weight=now_weight,**self.config['cic_config'])
                        else:
                            raise 
                        if data_main.debug:
                            print('self.config: ',self.config)
                            print('save_path: ',save_path)
                            print('mesh_data.mean(),mesh_data.std():',mesh_data.mean(),mesh_data.std())
                        np.save(save_path,mesh_data)
                    else:
                        print('skip mesh all_data.')
                    if self.config['main_config']['apply_crop_data']:
                        crop_data(save_path,**self.config['crop_config'])
            else:
                    now_weight=weight
                    save_path=self.config['main_config']['save_path']+os.sep+self.config['main_config']['load_dmh_dmp_type']+weight_type_str+'.npy'
                    save_path_folder=os.path.split(save_path)[0]
                    if not os.path.exists(save_path_folder):
                        os.makedirs(save_path_folder)
                    if self.config['main_config']['cic_software']=='nbodykit':
                        mesh_data=nbodykit_cic(pos,weight=now_weight,**self.config['cic_config'])
                    elif self.config['main_config']['cic_software']=='pylians':
                        mesh_data=pylians3_cic(pos,weight=now_weight,**self.config['cic_config'])
                    else:
                        raise 
                    mesh_data=mesh_data/mesh_data.mean()
                    np.save(save_path,mesh_data)
                    if self.config['main_config']['apply_crop_data']:
                        crop_data(save_path,**self.config['crop_config'])
                    if data_main.debug:
                        print('self.config: ',self.config)
                        print('save_path: ',save_path)
                        print('mesh_data.mean(),mesh_data.std():',mesh_data.mean(),mesh_data.std())
                    if self.config['main_config']['cal_linear_vel']:
                        pyfile='py_cic_linear_velocity.py'
                        if len(self.config['cic_config']):
                            raise
                        command='python %s %s 1200 512 0.59110725  --omega_m 0.268 --input_format binary_npy'%(pyfile,save_path)
                        os.system(command)
                        for i,axis in enumerate(['x','y','z']):
                            save_lv_path=save_path.replace('.npy','_v%sgrid512.npy'%(axis))
                            if self.config['main_config']['apply_crop_data']:
                                crop_data(save_lv_path,**self.config['crop_config'])
        return 0
    
if __name__=='__main__':
    logging.info("main start")
    if 0:
            with open('config.json') as f:
                basic_config = json.load(f)
            basic_config['crop_config']['one_dim_split_subbox_num']=[2,2,2]
            basic_config['crop_config']['global_max_index']=8
            basic_config['main_config']['cic_software']='nbodykit'
            basic_config['main_config']['load_dmh_dmp_type']='dmp'
            basic_config['main_config']['cal_linear_vel']=False
            for weight_type in [None ]:
                new_config=basic_config.copy()
                new_config['main_config']['weight_type']=weight_type
                data_main(config=new_config).cic_crop_forward()
    for one_dim_split_subbox_num in ([5,5,5],[4,4,4],[2,2,2],None):
        global_max_index=one_dim_split_subbox_num[0]*one_dim_split_subbox_num[1]*one_dim_split_subbox_num[2]
        if 0:#create dmp field(and mo)
            with open('config.json') as f:
                basic_config = json.load(f)
            #########################
            basic_config['main_config']['skip_mesh_global_cic_data']=True
            #########################
            basic_config['crop_config']['one_dim_split_subbox_num']=one_dim_split_subbox_num
            basic_config['crop_config']['global_max_index']=global_max_index
            basic_config['main_config']['cic_software']='nbodykit'
            basic_config['main_config']['load_dmh_dmp_type']='dmp'
            basic_config['main_config']['cal_linear_vel']=False
            for weight_type in ['momentum',None ]:
                new_config=basic_config.copy()
                new_config['main_config']['weight_type']=weight_type
                data_main(config=new_config).cic_crop_forward()
            
        if 1:#create dmh field(and lv).
            with open('config.json') as f:
                basic_config = json.load(f)
            basic_config['main_config']['cal_linear_vel']=False
            basic_config['crop_config']['one_dim_split_subbox_num']=one_dim_split_subbox_num
            basic_config['crop_config']['global_max_index']=global_max_index
            for software in ['nbodykit']:
                basic_config['main_config']['cic_software']=software
                basic_config['main_config']['save_path']="/Raid6/1b/xiaoxu/recon_vel/data/nbodykit/"
                                                        
                #changed: Add sparse samples generation
                if 0:  # Generate sparse samples
                    for dmh_range in ['dmh_rsd_sparse0~1e-4','dmh_rsd_sparse1e-4~1e-3','dmh_rsd_sparse1e-3~2e-3','dmh_rsd_sparse2e-3~3e-3']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=False
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range#.replace('_sparse','')  # Remove suffix for actual loading
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()

                #changed: Add noisy samples generation
                if 0:  # Generate noisy samples
                    for dmh_range in ['dmh_rsd_noise0~1e-4','dmh_rsd_noise1e-4~1e-3','dmh_rsd_noise1e-3~2e-3','dmh_rsd_noise2e-3~3e-3']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=False
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range##.replace('_noise','')  # Remove suffix for actual loading
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()
                
                #changed: Add sparse+noisy samples generation
                if 1:  # Generate sparse+noisy samples
                    for dmh_range in ['dmh_rsd_sparse_noise0~1e-4','dmh_rsd_sparse_noise1e-4~1e-3','dmh_rsd_sparse_noise1e-3~2e-3','dmh_rsd_sparse_noise2e-3~3e-3']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=False
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range#.replace('_sparse_noise','')  # Remove suffix for actual loading
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()
                if 1:
                    logging.info("for loop start")

                    for dmh_range in ['dmh_rsd_sparse_noise0~3e-3']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=True
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()
                if 1:
                    # Original dense samples (unchanged)
                    for dmh_range in ['dmh_rsd0~1e-4','dmh_rsd1e-4~1e-3','dmh_rsd1e-3~2e-3','dmh_rsd2e-3~3e-3']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=False
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()

                    for weight in [None,'mass']:
                        new_config=basic_config.copy()
                        new_config['main_config']['cal_linear_vel']=True
                        new_config['main_config']['load_dmh_dmp_type']='dmh_rsd0~3e-3'
                        new_config['main_config']['weight_type']=weight
                        data_main(config=new_config).cic_crop_forward()
                if 0:
                    for dmh_range in ['dmh_norsd','dmh_norsd3e-3~8e-3','dmh_norsd8e-3~1.3e-2','dmh_norsd1.3e-2~1.8e-2']:
                        for weight in [None,'mass']:
                            new_config=basic_config.copy()
                            new_config['main_config']['cal_linear_vel']=False
                            new_config['main_config']['load_dmh_dmp_type']=dmh_range
                            new_config['main_config']['weight_type']=weight
                            data_main(config=new_config).cic_crop_forward()
                if 0:
                    for weight in [None,'velocity','momentum']:
                        new_config=basic_config.copy()
                        new_config['main_config']['cal_linear_vel']=False
                        new_config['main_config']['load_dmh_dmp_type']='dmp'
                        new_config['main_config']['weight_type']=weight
                        data_main(config=new_config).cic_crop_forward()