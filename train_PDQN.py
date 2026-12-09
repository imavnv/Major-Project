#!python3
import time
import numpy as np
import os
import scipy.stats as st
import copy 
# os.chdir('/home/chan/PDQN/') 
from pdqn import PDQNAgent
from env import env_PowerAllocation
import tool as t

# os.environ['CUDA_VISIBLE_DEVICES']='0'

if __name__ == '__main__':
    batch_size=128
    initial_memory_threshold=128
    replay_memory_size=20000 
    epsilon_initial=1
    epsilon_steps=1000
    epsilon_final=0.01
    gamma=0.95
    clip_grad=1
    inverting_gradients=True
    seed=0
    layers_actor_param =[256]
    actor_param_kwargs={'hidden_layers': layers_actor_param, 'output_layer_init_std': 1e-5,'squashing_function': False,'activation': "relu"}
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
    layers_actor=[512,128,16]
    actor_kwargs={'hidden_layers': layers_actor, 'output_layer_init_std': 1e-5,'action_input_layer': action_input_layer,'activation': "relu"}
    
    dic_info_key = ['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference','Backhaul Difference','SINRdb','QoS Difference','Throughput']
    dic_info={key_dic_info:{term: [] for term in dic_info_key} for key_dic_info in ['1','2','3','4','5','6','7','8']  }
    dic_info_ori_key = ['Energy Efficiency','Backhaul Cost','QoS Good', 'QoS Gurantee', 'QoS Bad','System Throughput','QoS Squared Difference']
    dic_info_ori={key_dic_info:{term: [] for term in dic_info_ori_key} for key_dic_info in ['1','2','3','4','5','6','7','8'] }
    
    a_info={'c':[],'P':[]}
    dic_store={'a':[],'ddpg_s':[],'r':[],'dqn_s':[],'dqn_Q':[]}
    dic_NN_output={'actor':[],'critic':[],'dqn_q_eval':[],'dqn_q_target':[]}
    num_back=0
    QoS_R=[]
    debug_PNN=[]  
    debug_backhaul=[]
    debug_BSbackhaul=[]
    debug_episode_back=[]
    train_channel_episode=[]
    
    scale_actions = True
    initialise_params = False
    use_ornstein_noise=True
    save_freq = 100
    title="PDQN_cc_s11_r11_0dB_N3_1"
    save_dir ="results_PDQN_5v3" 
    load = False 
    load_dir ="results/"+title+"0"
    load_num="999"
    threshold = 0.005
    start_episode=0
    MAXepisode = 100000
    MAXstep = 100
    realization=500
    lambda1=0.43
    lambda2=0.16
    lambda3=0
    mean_name='mean_std_cc_ct_0dB_s11_nv51_nobackhaul_new_N3_SBS3_UE5_3v3.csv'
    scenario_name = 'EnvInfo_3'
    mean_flage=False
    
    env = env_PowerAllocation(lambda1=lambda1,lambda2=lambda2,lambda3=lambda3,MAXepisode=MAXepisode,n_baseline=1)
    env.load(name=scenario_name) 
    env.mean_std(10**6,mean_flage,mean_name)
    num_actions = env.action_space[0]
    s_dim = env.nUE
    
    if save_freq > 0 and save_dir:
        save_dir = os.path.join(save_dir, title + "{}".format(str(seed)))
        os.makedirs(save_dir, exist_ok=True)
        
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
    
    initial_params_ = list(np.random.uniform(0,env.P_Max_SBS,num_actions*5)) 
    if scale_actions:
        for a in range (num_actions*5):
            initial_params_[a] = 2. * (initial_params_[a] - 0) / (env.P_Max_SBS - 0) - 1.
    if initialise_params:
        initial_weights = np.zeros((num_actions*5,s_dim))
        initial_bias = np.zeros(num_actions*5)
        for a in range (num_actions*5):
            initial_bias[a] = initial_params_[a]
        agent.set_action_parameter_passthrough_weights(initial_weights, initial_bias)
    
    start_time = time.time()
    total_step=start_episode*MAXstep
    cont = True  
    episode=0
    episode_r_list=[]
    
    while cont:
        episode=episode+1
        print(episode, 'episode--------------------------')
        if save_freq > 0 and save_dir and episode % save_freq == 0:
            agent.save_models(os.path.join(save_dir, str(episode)))
        s = env.reset()
        s = np.asarray(list(s), dtype=np.float32) # FIXED NUMPY 2.0
        c1, PNN1, all_action_parameters = agent.act(s)   
        P1 = t.p_normalize(env.P_Max_SBS,PNN1)
        train_channel_episode.append(env.G) 
        episode_r=[]
        tstep=0
        if total_step>50000:
              break
        while True:
            tstep = tstep + 1
            total_step = total_step + 1
            print('Iteration '+str(total_step)+'=======================================')
            info1, lis_info1, s_, info_ori1, done1,debug_info1,QoS_R1 = env.step_train(c1,P1,False,True,True,episode-1,tstep-1)
            s_ = np.asarray(list(s_), dtype=np.float32) # FIXED NUMPY 2.0
            R1,Energy_Efficiency1,Backhaul_cost1,QoS_good1,QoS_gurantee1,QoS_bad1,sum_c_Throughput1,QoS_squaredD1 =info1  
            Energy_Efficiency_ori1,Backhaul_cost_ori1,QoS_good_ori1,QoS_gurantee_ori1,QoS_bad_ori1,sum_c_Throughput_ori1,QoS_squaredD_ori1=info_ori1
            Backhaul_difference1,SINRdb1,QoS_difference1,c_Throughput_ori1 = lis_info1
            Throughput_SBS_threshold,Throughput_BS = debug_info1
            debug_backhaul.append(Throughput_SBS_threshold)
            debug_BSbackhaul.append(Throughput_BS)
            QoS_R.append(QoS_R1)
            
            c1_, PNN1_, all_action_parameters_ = agent.act(s_)
            P1_ = t.p_normalize(env.P_Max_SBS,PNN1_)
            agent.step(s, (c1, all_action_parameters), R1, s_,  (c1_, all_action_parameters_), done1 )
            dic_store['a'].append([c1]+P1)
            dic_store['r'].append(R1)
            dic_store['ddpg_s'].append(s)
            debug_PNN.append(PNN1)
            
            key_info=['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference']           
            key_info_lis=['Backhaul Difference','SINRdb','QoS Difference','Throughput']
            dic_info = t.inst_info(dic_info,(key_info,key_info_lis),((info1,info1),lis_info1),1)
            dic_info_ori = t.inst_info(dic_info_ori,dic_info_ori_key,(info_ori1,info_ori1),0)
            
            t.print_info((env.UE2TP[c1],P1),s) 
            a_info['c'].append(env.UE2TP[c1])
            a_info['P'].append(10*np.log10(P1*1000))
            episode_r.append(R1)
            
            c1, P1, all_action_parameters = c1_, P1_, all_action_parameters_
            s = s_
            if done1:
                num_back=num_back+1
                debug_episode_back.append(episode)
            if (tstep>=MAXstep) or done1:
                break
            
        agent.end_episode()
        episode_r_list.append(np.mean([episode_r])) 
        if (episode>=MAXepisode) :
            print('MAXepisode')
            cont=False
        if (episode>100):
            m = np.mean([episode_r_list[episode-100:episode-1]])
            not_convergence = [1 for i in episode_r_list[episode-100:episode-1] if abs(i-m)> threshold]
            if sum(not_convergence)==0:
                print('Convergence')
                cont=False
    
    end_time = time.time()
    if episode>=MAXepisode:
        print('MAXepisode')
    else:
        print('episode=',episode)
       
    print("Training took %.2f seconds" % (end_time - start_time))
    print('(violate)num_back=',num_back,'/',total_step,' ',num_back/total_step*100,'%')
    num_QoS=sum([1 for k in QoS_R if k==1 ])
    print('(follow) Qos',num_QoS,'/',total_step,' ',num_QoS/total_step*100,'%')
    
    if save_freq > 0 and save_dir:
        agent.save_models(os.path.join(save_dir, '_done'))   
   
    key_avg=['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference']
    dic_avg_info = t.train_avg_info(dic_info,key_avg,realization)
    t.train_plot_avg(dic_avg_info,key_avg,realization,'normalize',save_dir+'/train_')
    
    dic_avg_info_ori = t.train_avg_info(dic_info_ori,dic_info_ori_key,realization)
    t.train_plot_avg(dic_avg_info_ori,dic_info_ori_key,realization,'original',save_dir+'/train_')
    
    import matplotlib.pyplot as plt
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

    key_individual=['Backhaul Difference','SINRdb','QoS Difference', 'Throughput']
    save,save_ori= test_plot_individual(env,dic_info['1'],'1',key_individual,realization,save_dir+'/train_')
    
    t.writeCSV(dic_avg_info,dic_avg_info_ori,save,dic_info_ori_key,key_individual,key_avg,save_dir+'/train',0)
      
    t.writeCSI(save_dir+'/CSI',train_channel_episode)
    
    threshold=7.5
    m = np.mean([episode_r_list[episode-100:episode-1]])
    not_convergence = [1 for i in episode_r_list[episode-100:episode-1] if abs(i-m)> threshold]
    if sum(not_convergence)==0:
        print('Convergence')
    else:
        print('not')