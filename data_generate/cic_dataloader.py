import os
import numpy as np

class load_cic:

    debug=True

    def get_cic_delta_path(root_path,
                weight_type,
                load_dmh_dmp_type,
                load_index=None,load_index_max=None):
        if type(weight_type)==type(None):
            save_path=root_path+os.sep+load_dmh_dmp_type+'.npy'
        else:
            weight_type_str='' if weight_type==None else '_'+weight_type
            save_path=root_path+os.sep+load_dmh_dmp_type+weight_type_str+'.npy'

        if load_index!=None and load_index_max!=None and load_index_max!=1:
            save_path=save_path.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
        if load_cic.debug:
            print('now save_path: ',save_path)
        return save_path
    
    def load_cic_delta(**kwargs):
        return np.load(load_cic.get_cic_delta_path(**kwargs))

    def __load_vel_or_mo(save_path,save_path_deltaplus1,convert_type='mo2vel'):
        assert convert_type in ['mo2vel','vel2mo'],"convert_type in ['mo2vel','vel2mo']!"
        if load_cic.debug:
            print('save_path,save_path_deltaplus1: ',save_path,save_path_deltaplus1)
        if convert_type=='mo2vel':
            return np.load(save_path)/(np.load(save_path_deltaplus1)+1e-3)
        if convert_type=='vel2mo':
            return np.load(save_path)*np.load(save_path_deltaplus1)


    def load_cic_vel_mo(root_path,
                        weight_type='',vel_or_mo='velocity',load_lv=False,load_dmh_dmp_type=None,
                        load_index=None,load_index_max=None):
        assert weight_type in [None,'mass'],"weight_type in [None,'mass']"
        assert vel_or_mo in ['velocity','momentum'],"weight_type in ['velocity','momentum']"
        if load_lv and load_dmh_dmp_type=='dmp':
            assert False,"load_lv and load_dmh_dmp_type=='dmp' can not be True!"
        if weight_type=='mass' and (not load_lv):
            assert False,"weight_type=='mass' and (not load_lv) can not be True!"
        all_data   =[]  
        
        if not load_lv:
            for axis in ['x','y','z']:
                weight_type_str=''
                save_path_temp=root_path+os.sep+load_dmh_dmp_type+'_momentum'+'_'+axis+'.npy'
                save_path_deltaplus1=root_path+os.sep+load_dmh_dmp_type+weight_type_str+'.npy'
                if vel_or_mo=='velocity':
                    if load_index!=None and load_index_max!=None:
                        save_path_temp=save_path_temp.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                        save_path_deltaplus1_temp=save_path_deltaplus1.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                    all_data.append(load_cic.__load_vel_or_mo(save_path_temp,save_path_deltaplus1_temp,'mo2vel'))
                else:
                    if load_index!=None and load_index_max!=None:
                        save_path_temp=save_path_temp.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                    all_data.append(np.load(save_path_temp))
        else:
            for axis in ['x','y','z']:
                add_str='_v%sgrid512'%(axis)
                weight_type_str='' if weight_type==None else '_'+weight_type
                save_path_deltaplus1=root_path+os.sep+load_dmh_dmp_type+weight_type_str+'.npy'
                save_path_temp=root_path+os.sep+load_dmh_dmp_type+weight_type_str+add_str+'.npy'
                if vel_or_mo=='momentum':
                    if load_index!=None and load_index_max!=None:
                        save_path_temp=save_path_temp.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                        save_path_deltaplus1_temp=save_path_deltaplus1.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                    all_data.append(load_cic.__load_vel_or_mo(save_path_temp,save_path_deltaplus1_temp,'vel2mo'))
                else:
                    if load_index!=None and load_index_max!=None:
                        save_path_temp=save_path_temp.replace('.npy',str(load_index_max)+os.sep+str(load_index)+'.npy')
                    all_data.append(np.load(save_path_temp))
        return np.array(all_data).astype(np.float64)
