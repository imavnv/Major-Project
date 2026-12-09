#!python3
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import Counter
from torch.autograd import Variable
import time
import scipy.stats as st
import copy
import matplotlib.pyplot as plt
import os 
# os.chdir('/home/chan/PDQN/') 
# os.environ['CUDA_VISIBLE_DEVICES']='1'
from agent import Agent
from memory.memory import Memory
from utils import soft_update_target_network, hard_update_target_network
from utils.noise import OrnsteinUhlenbeckActionNoise
from env import env_PowerAllocation
import tool as t
from pdqn import PDQNAgent
from DQN import DQNAgent

if __name__ == '__main__':
    batch_size=128
    initial_memory_threshold=128
    replay_memory_size=20000 
    epsilon_initial=1
    epsilon_steps=1000
    epsilon_final=0.01
    gamma=0.95
    clip_grad=1
    use_ornstein_noise= False 
    inverting_gradients= True 
    seed=0
    save_freq = 100
    learning_rate_actor_param=0.00001
    tau_actor_param=0.001
    average=False
    weighted=False
    random_weighted=False
    indexed=False
    zero_index_gradients=False
    tau_actor=0.1  
    learning_rate_actor=0.00001
    action_input_layer=0
    
    dic_info_key = ['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference','Backhaul Difference','SINRdb','QoS Difference','Throughput']
    dic_info={key_dic_info:{term: [] for term in dic_info_key} for key_dic_info in ['1','2','3','4','5','6']  }
    dic_info_no_back={key_dic_info:{term: [] for term in dic_info_key} for key_dic_info in ['1','2','3','4','5','6']  }
    dic_info_ori_key = ['Energy Efficiency','Backhaul Cost','QoS Good', 'QoS Gurantee', 'QoS Bad','System Throughput','QoS Squared Difference']
    dic_info_ori={key_dic_info:{term: [] for term in dic_info_ori_key} for key_dic_info in ['1','2','3','4','5','6'] }
    dic_info_ori_no_back={key_dic_info:{term: [] for term in dic_info_ori_key} for key_dic_info in ['1','2','3','4','5','6'] }
    a_info={'c':[],'P':[]}
    dic_store={'a':[],'ddpg_s':[],'r':[],'dqn_s':[],'dqn_Q':[]}
    dic_NN_output={'actor':[],'critic':[],'dqn_q_eval':[],'dqn_q_target':[]}
    num_back=0
    debug_QoSr={i:[] for i in ['1','2','3','4','5','6']}
    debug_PNN=[]  
    debug_backhaul=[]
    debug_BSbackhaul=[]
    debug_channel_episode=[]
    debug_episode_back=[]
    debug_s=[]
    
    scale_actions = True
    initialise_params = False
    MAXepisode = 200
    MAXepisode_train = 1000
    MAXstep = 100
    realization=100
    title="PDQN1"
    n_baseline=6
    load_dir ="results_PDQN_5v3/PDQN_cc_s11_r11_0dB_N3_10"
    load_num="_done"
    load_dirDQN ="results_DQN_5v3/PDQN_cc_s11_r11_0dB_N3_10"
    load_numDQN="_done"
    layers_actor=[512,128,16]
    actor_kwargs={'hidden_layers': layers_actor, 'output_layer_init_std': 1e-5,'action_input_layer': action_input_layer,'activation': "relu"}
    layers_actor_param =[256]
    actor_param_kwargs={'hidden_layers': layers_actor_param, 'output_layer_init_std': 1e-5,'squashing_function': False,'activation': "relu"}
    name='mean_std_cc_ct_0dB_s11_nv51_nobackhaul_new_N3_SBS3_UE5_3v3.csv'
    scenario_name='EnvInfo_3'
    lambda1=0.43
    lambda2=0.16
    lambda3=0
    result_save=load_dirDQN+'/test_testChannel_block_fading'

    env = env_PowerAllocation(lambda1=lambda1,lambda2=lambda2,lambda3=lambda3,MAXepisode=MAXepisode,n_baseline=n_baseline)
    env.load(name=scenario_name)
    env.mean_std(10**5,False,name)
    num_actions = env.action_space[0]
    s_dim = env.nUE
    read_train_channel_episode = t.readCSI('CSI',env.nSBS,env.nUE,MAXepisode)

    agent_class = PDQNAgent
    agent = agent_class(s_dim=s_dim, action_space=env.action_space,nUE=env.nUE,
                        batch_size=batch_size,learning_rate_actor=learning_rate_actor,learning_rate_actor_param=learning_rate_actor_param,
                        epsilon_steps=epsilon_steps,epsilon_final=epsilon_final,gamma=gamma,
                        clip_grad=clip_grad,indexed=indexed,average=average,
                        random_weighted=random_weighted,tau_actor=tau_actor,weighted=weighted,
                        tau_actor_param=tau_actor_param,initial_memory_threshold=initial_memory_threshold,
                        use_ornstein_noise=use_ornstein_noise,replay_memory_size=replay_memory_size,inverting_gradients=inverting_gradients,
                        actor_kwargs=actor_kwargs,actor_param_kwargs=actor_param_kwargs,
                        zero_index_gradients=zero_index_gradients,seed=seed)

    power_level=5  # <--- CHANGED FROM 5 TO 2
    agent_classDQN = DQNAgent
    agentDQN = agent_classDQN(s_dim=s_dim, action_space=env.action_space,nUE=env.nUE,
                        power_level=power_level,batch_size=batch_size,learning_rate_actor=learning_rate_actor,
                        epsilon_steps=epsilon_steps,epsilon_final=epsilon_final,gamma=gamma,
                        clip_grad=clip_grad,indexed=indexed,average=average,
                        random_weighted=random_weighted,tau_actor=tau_actor,weighted=weighted,
                        initial_memory_threshold=initial_memory_threshold,
                        use_ornstein_noise=use_ornstein_noise,replay_memory_size=replay_memory_size,inverting_gradients=inverting_gradients,
                        actor_kwargs=actor_kwargs,
                        zero_index_gradients=zero_index_gradients,seed=seed)
                        
    agent.load_models(prefix = os.path.join(load_dir, load_num))
    agentDQN.load_models(prefix = os.path.join(load_dirDQN, load_numDQN))
    
    start_time = time.time()
    total_step=0
    done1 = True
    s = env.reset()
    s = np.asarray(list(s), dtype=np.float32) # <--- FIXED NUMPY 2.0

    for episode in range(MAXepisode):
        print(episode, 'episode-----------')
        for timestep in range(MAXstep):
            total_step = total_step + 1
            print('Iteration '+str(total_step)+'=======================================')
            
            # 1 P-DQN
            c1, PNN1, all_action_parameters = agent._act(s)
            P1 = t.p_normalize(env.P_Max_SBS,PNN1)
            info1, lis_info1, s_, info_ori1, done1,debug_info1,QoS_R1 = env.step(c1,P1,False,True,'1',episode,timestep)
            debug_QoSr['1'].append(QoS_R1)
            s_ = np.asarray(list(s_), dtype=np.float32) # <--- FIXED NUMPY 2.0
            
            # 2 Nearest SBS
            c2 = int(env.baseline1())
            a2 = env.randomP(c2,True)
            info2, lis_info2,_,info_ori2,_ ,_,QoS_R2 = env.step(c2,a2,True,False,'2',episode,timestep)
            debug_QoSr['2'].append(QoS_R2)
            
            # 3 Best Channel
            c3 = int(env.baseline2())
            a3 = env.randomP(c3,True)
            info3, lis_info3,_,info_ori3,_,_,QoS_R3= env.step(c3,a3,True,False,'3',episode,timestep)
            debug_QoSr['3'].append(QoS_R3)
            
            # 4 P-DQN Assoc + Random Power
            c4 = copy.deepcopy(c1)
            a4 = env.randomP(c4,False)
            info4, lis_info4,_,info_ori4,_,_,QoS_R4 = env.step(c4,a4,False,False,'4',episode,timestep) 
            debug_QoSr['4'].append(QoS_R4)
            
            # 5 Random Assoc + P-DQN Power
            a5 = copy.deepcopy(P1)
            c5 = env.randomC(a5)
            info5, lis_info5,_,info_ori5,_,_,QoS_R5= env.step(c5,a5,True,False,'5',episode,timestep) 
            debug_QoSr['5'].append(QoS_R5)
            
            # 6 DQN
            a6 = agentDQN.act(s)   
            c6,P6=agentDQN.action_decoder(a6, env.P_Max_SBS)
            info6, lis_info6, _, info_ori6,_,_,QoS_R6 = env.step(c6,P6,False,True,'6',episode,timestep)
            debug_QoSr['6'].append(QoS_R6)

            key_info=['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference']           
            key_info_lis=['Backhaul Difference','SINRdb','QoS Difference','Throughput']
            dic_info = t.test_inst_info(dic_info,(key_info,key_info_lis),((info1,info2,info3,info4,info5,info6),(lis_info1,lis_info2,lis_info3,lis_info4,lis_info5,lis_info6)),1)
            dic_info_ori = t.test_inst_info(dic_info_ori,dic_info_ori_key,(info_ori1,info_ori2,info_ori3,info_ori4,info_ori5,info_ori6),0)

            t.test_print_info(((env.UE2TP[c1],P1),(env.ori_UE2TP[c2],a2),(env.ori_UE2TP[c3],a3),(env.UE2TP[c4],a4),(env.ori_UE2TP[c5],a5),(env.ori_UE2TP[c6],P6)),s)
            a_info['c'].append(env.UE2TP[c1])
            a_info['P'].append(10*np.log10(P1*1000))
            
            s = s_
            
            if done1:
                num_back=num_back+1
                debug_episode_back.append(episode)
                print('violate backhaul')               
            else:
                dic_info_no_back = t.test_inst_info(dic_info_no_back,(key_info,key_info_lis),((info1,info2,info3,info4,info5,info6),(lis_info1,lis_info2,lis_info3,lis_info4,lis_info5,lis_info6)),1)
                dic_info_ori_no_back = t.test_inst_info(dic_info_ori_no_back,dic_info_ori_key,(info_ori1,info_ori2,info_ori3,info_ori4,info_ori5,info_ori6),0)

    end_time = time.time()
    print('num_back=',num_back,'/',total_step,' ',num_back/total_step*100,'%')
    print("Training took %.2f seconds" % (end_time - start_time))
    for i in debug_QoSr:
        num_QoS=sum([1 for k in debug_QoSr[i] if k==1 ])
        print('[',i,']satify Qos',num_QoS,'/',total_step,' ',num_QoS/total_step*100,'%')

    key_avg=['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference']
    dic_avg_info = t.test_avg_info(dic_info,key_avg,realization)
    t.test_plot_avg(dic_avg_info,key_avg,realization,'normalize',result_save)
    
    dic_avg_info_ori = t.test_avg_info(dic_info_ori,dic_info_ori_key,realization)
    t.test_plot_avg(dic_avg_info_ori,dic_info_ori_key,realization,'original',result_save)
    
    dic_avg_info_ori_no_back = t.test_avg_info(dic_info_ori_no_back,dic_info_ori_key,realization)
    t.test_plot_avg(dic_avg_info_ori_no_back,dic_info_ori_key,realization,'no_back_original',result_save)
    
    def test_plot_individual(env,dic_info,method_index,key_plot,n,save_dir):    
        nTerm = [env.nSBS, env.nUE, env.nUE, env.nUE]
        title=['['+method_index+']'+i+' with '+str(n)+' Realizations' for i in key_plot]   
        ylabel=key_plot
        xlabel='Training Steps (x'+str(n)+')'   
        label=['SBS','UE','UE','UE']
        color=['r','b','g','c','m','y','k','b']
        linestyle=['-','--',':',':','-']

        save={name:[[] for i in range(num)] for name,num in zip(key_plot,nTerm)}
        save_ori={name:[[] for i in range(num)] for name,num in zip(key_plot,nTerm)}
        for i,key in enumerate(key_plot):
            difference = dic_info[key]
            temp_list=[]
            for y in range(nTerm[i]):
                    temp_list.append([difference[x][y] for x in range(len(difference))])
            for length in range(len(temp_list)):
                Bl=[sum(temp_list[length][j*n:(j+1)*n])/n for j in range(int(len(temp_list[length])/n))]
                save[key][length]=Bl
                Bl_ori=[temp_list[length][j*n:(j+1)*n] for j in range(int(len(temp_list[length])/n))]
                for ori in Bl_ori:
                    save_ori[key][length]=save_ori[key][length]+ori
                plt.plot(np.arange(len(Bl)), Bl,label=label[i]+str(length),color=color[length],linestyle=linestyle[0])

            plt.legend(loc='upper right')
            plt.title(title[i])
            plt.ylabel(ylabel[i])
            plt.xlabel(xlabel)
            plt.savefig(save_dir+title[i]+'.png')
            plt.show()
        return save,save_ori

    
      # --- CUSTOM PLOT FOR FIGURE 5 (INTERFERENCE) ---
        # --- CUSTOM PLOT FOR FIGURE 5 (INTERFERENCE) ---
    print("Generating Figure 5 (Interference)...")
    
    methods = ['1', '2', '3', '4', '5', '6']
    titles = ['(a) P-DQN', '(b) Nearest SBS + Random Power', '(c) Best Channel + Random Power', 
              '(d) P-DQN Association + Random Power', '(e) Random Association + P-DQN Power', '(f) DQN']
    
    fig, axes = plt.subplots(6, 1, figsize=(10, 18))
    
    for idx, method in enumerate(methods):
        ax = axes[idx]
        for ue_idx in range(env.nUE):
            ue_key = 'UE' + str(ue_idx)
            
            # The data is nested by episode, then by UE
            # Flatten it across all episodes
            interference_data = []
            for episode in range(MAXepisode):
                if str(episode) in env.debug_I[method]:
                    interference_data.extend([step_data[0] for step_data in env.debug_I[method][str(episode)][ue_key]])
            
            interference_data = np.array(interference_data)
            
            # Smooth it: average every 100 steps
            smoothed = [np.mean(interference_data[i*100:(i+1)*100]) for i in range(len(interference_data)//100)]
            
            ax.plot(smoothed, label=f'UE{ue_idx}', color=['r','b','g','c','m'][ue_idx], linewidth=1.5)
        
        ax.set_title(titles[idx], fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Interference', fontsize=10)
        ax.set_xlabel('Steps (x100)', fontsize=10)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(result_save + '_Interference_Combined.png', dpi=300)
    plt.show()

    key_individual=['Backhaul Difference','SINRdb','QoS Difference', 'Throughput']
    save=[]
    ori_save=[]
    for i in ['1','2','3','4','5','6']:
        save_avg,save_ori=test_plot_individual(env,dic_info[i],i,key_individual,realization,result_save)
        save.append(save_avg)
        ori_save.append(save_ori)
        
    t.writeCSV(dic_avg_info,dic_avg_info_ori,save,dic_info_ori_key,key_individual,key_avg,result_save,1)
    t.writeCSV(dic_info,dic_info_ori,ori_save,dic_info_ori_key,key_individual,key_avg,result_save+'_original',1)
    t.writeCSV_nobackhaul(dic_info_no_back,dic_avg_info_ori_no_back,dic_info_ori_key,key_avg,result_save+'_original_nobackhaul')

    test_debug_I = env.debug_I
    test_debug_UE_throughput = env.debug_UE_throughput
    test_debug_SBS_throughput = env.debug_SBS_throughput
    test_debug_SBS_threshold = env.debug_SBS_threshold
    test_debug_c = env.debug_c
    test_debug_p = env.debug_p
    test_debug_backhaul = env.debug_backhaul
    test_debug_QoS = env.debug_QoS
    test_debug_system_throughput = env.debug_system_throughput
    test_debug_system_energy = env.debug_system_energy

    debug_dic_info_EE_key = ['System Power','Operational Power','Transmit Power','System Throughput']
    debug_dic_info_EE = {key_dic_info:{name_EE:[] for name_EE in debug_dic_info_EE_key} for key_dic_info in ['1','2','3','4','5','6'] }

    for iMETHOD in ['1','2','3','4','5','6']:
        for index,nameEE in enumerate(debug_dic_info_EE_key[:3]):
            debug_dic_info_EE[iMETHOD][nameEE]=[episode_EE[index] for episode in range(MAXepisode) for episode_EE in test_debug_system_energy[iMETHOD][str(episode)] ]          
        debug_dic_info_EE[iMETHOD]['System Throughput']=[episode_EE for episode in range(MAXepisode) for episode_EE in test_debug_system_throughput[iMETHOD][str(episode)] ]

    t.writeEE(debug_dic_info_EE,debug_dic_info_EE_key,result_save)

    debug_dic_info_I_key = ['Interference','Intra-cluster Interference','Inter-cluster Interference']
    debug_I={i:{'UE'+str(j):[] for j in range(env.nUE)} for i in debug_dic_info_I_key}
    debug_dic_info_I = {key_dic_info:copy.deepcopy(debug_I) for key_dic_info in ['1','2','3','4','5','6'] }
    
    for index,name_I in enumerate(debug_dic_info_I_key):
        for iUE in ['UE'+str(i) for i in range(env.nUE) ]:
            for iMETHOD in [str(k+1) for k in range(6)]:
                debug_dic_info_I[iMETHOD][name_I][iUE]=[episode_I[index] for episode in range(MAXepisode) for episode_I in copy.deepcopy(test_debug_I[iMETHOD][str(episode)][iUE])]

    t.writeI(debug_dic_info_I,debug_dic_info_I_key,env.nUE,result_save)

    debug_dic_info_action_key = ['Association','Power Allocation']
    debug_dic_info_action = {key_dic_info:{name_action:[] for name_action in debug_dic_info_action_key} for key_dic_info in [str(i+1) for i in range(n_baseline)]  }

    for iMETHOD in [str(i+1) for i in range(n_baseline)] :
        debug_dic_info_action[iMETHOD]['Association'] = [ test_debug_c[iMETHOD][str(episode)] for episode in range(MAXepisode) ]
        debug_dic_info_action[iMETHOD]['Power Allocation'] = [ test_debug_p[iMETHOD][str(episode)] for episode in range(MAXepisode) ]

    t.writeAction(debug_dic_info_action,debug_dic_info_action_key,result_save)