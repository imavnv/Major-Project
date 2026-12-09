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
from agent import Agent
from memory.memory import Memory
from utils import soft_update_target_network, hard_update_target_network
from utils.noise import OrnsteinUhlenbeckActionNoise
from env import env_PowerAllocation
import tool as t


class QActor(nn.Module):
    def __init__(self, state_size, action_size, action_parameter_size, hidden_layers=(100,), action_input_layer=0,
                 output_layer_init_std=None, activation="relu", **kwargs):
        super(QActor, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.action_parameter_size = action_parameter_size
        self.activation = activation
        
        self.layers = nn.ModuleList()
        self.state_input_layer = nn.Linear(self.state_size, hidden_layers[0])      
        self.action_input_layer = nn.Linear(self.action_parameter_size, hidden_layers[1])
        nh = len(hidden_layers)
        for i in range(1, nh):
            self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
        self.layers.append(nn.Linear(hidden_layers[nh-1], self.action_size))
        self.value_layer = nn.Linear(hidden_layers[nh-1], 1)
        
        nn.init.kaiming_normal_(self.state_input_layer.weight, nonlinearity=activation)
        nn.init.zeros_(self.state_input_layer.bias)
        nn.init.kaiming_normal_(self.action_input_layer.weight, nonlinearity=activation)
        nn.init.zeros_(self.action_input_layer.bias)
        for i in range(0, len(self.layers) - 1):
            nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity=activation)
            nn.init.zeros_(self.layers[i].bias)
        nn.init.normal_(self.layers[-1].weight, mean=0., std=output_layer_init_std)
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.value_layer.weight, mean=0., std=output_layer_init_std)
        nn.init.zeros_(self.value_layer.bias)
        
    def forward(self, state, action_parameters):
        negative_slope = 0.01
        num_layers = len(self.layers)
        if self.activation == "relu":
            x = F.relu(self.state_input_layer(state))
            x = F.relu(self.layers[0](x))
            x = F.relu(self.action_input_layer(action_parameters)) + x 
        elif self.activation == "leaky_relu":
            x = F.leaky_relu(self.state_input_layer(state), negative_slope)
            x = F.leaky_relu(self.layers[0](x), negative_slope)
            x = F.leaky_relu(self.action_input_layer(action_parameters), negative_slope) + x
        else:
            raise ValueError("Unknown activation function "+str(self.activation))
        for i in range(1, num_layers - 1):
            if self.activation == "relu":
                x = F.relu(self.layers[i](x))
            elif self.activation == "leaky_relu":
                x = F.leaky_relu(self.layers[i](x), negative_slope)
            else:
                raise ValueError("Unknown activation function "+str(self.activation))
        V = self.value_layer(x)
        A = self.layers[-1](x)
        Q = V + A
        return Q


class ParamActor(nn.Module):
    def __init__(self, state_size, action_size, action_parameter_size, hidden_layers, squashing_function=False,
                 output_layer_init_std=None, init_type="kaiming", activation="relu", init_std=None):
        super(ParamActor, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.action_parameter_size = action_parameter_size
        self.squashing_function = squashing_function
        self.activation = activation
        if init_type == "normal":
            assert init_std is not None and init_std > 0
        assert self.squashing_function is False

        self.layers = nn.ModuleList()
        inputSize = self.state_size
        if hidden_layers is not None:
            nh = len(hidden_layers)
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            for i in range(1, nh):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            lastHiddenLayerSize = hidden_layers[nh - 1]
        self.action_parameters_output_layer = nn.Linear(lastHiddenLayerSize, self.action_parameter_size) 
        self.action_parameters_passthrough_layer = nn.Linear(self.state_size, self.action_parameter_size) 

        for i in range(0, len(self.layers)):
            if init_type == "kaiming":
                nn.init.kaiming_normal_(self.layers[i].weight, nonlinearity=activation)
            elif init_type == "normal":
                nn.init.normal_(self.layers[i].weight, std=init_std)
            else:
                raise ValueError("Unknown init_type "+str(init_type))
            nn.init.zeros_(self.layers[i].bias)
        if output_layer_init_std is not None:
            nn.init.normal_(self.action_parameters_output_layer.weight, std=output_layer_init_std)
        else:
            nn.init.zeros_(self.action_parameters_output_layer.weight)
        nn.init.zeros_(self.action_parameters_output_layer.bias)
        nn.init.zeros_(self.action_parameters_passthrough_layer.weight)
        nn.init.zeros_(self.action_parameters_passthrough_layer.bias)

        self.action_parameters_passthrough_layer.requires_grad = False
        self.action_parameters_passthrough_layer.weight.requires_grad = False
        self.action_parameters_passthrough_layer.bias.requires_grad = False

    def forward(self, state):
        x = state
        negative_slope = 0.01
        num_hidden_layers = len(self.layers) 
        for i in range(0, num_hidden_layers):
            if self.activation == "relu":
                x = F.relu(self.layers[i](x))
            elif self.activation == "leaky_relu":
                x = F.leaky_relu(self.layers[i](x), negative_slope)
            else:
                raise ValueError("Unknown activation function "+str(self.activation))
        action_params = self.action_parameters_output_layer(x)
        action_params += self.action_parameters_passthrough_layer(state)
        
        if self.squashing_function:
            assert False
            action_params = action_params.tanh()
            action_params = action_params * self.action_param_lim
        
        action_params = torch.sigmoid(action_params)
        return action_params 


class PDQNAgent(Agent):
    NAME = "P-DQN Agent"

    def __init__(self, s_dim, action_space, nUE, actor_class=QActor, actor_kwargs={},
                 actor_param_class=ParamActor, actor_param_kwargs={},
                 epsilon_initial=1.0, epsilon_final=0.05, epsilon_steps=10000,
                 batch_size=64, gamma=0.99, tau_actor=0.01, tau_actor_param=0.001,
                 replay_memory_size=1000000, learning_rate_actor=0.0001,
                 learning_rate_actor_param=0.00001, initial_memory_threshold=0,
                 use_ornstein_noise=False, loss_func=F.mse_loss, clip_grad=10,
                 inverting_gradients=False, zero_index_gradients=False,
                 indexed=False, weighted=False, average=False, random_weighted=False,
                 device="cuda" if torch.cuda.is_available() else "cpu", seed=None):
        super(PDQNAgent, self).__init__(s_dim, action_space)
        self.device = torch.device(device)
        self.nUE = nUE
        
        self.num_actions = self.action_space[0]
        self.action_parameter_sizes = np.array([self.action_space[1][i][0].shape for i in range(self.num_actions)])
        self.action_parameter_size = int(self.action_parameter_sizes.sum())
        self.action_max = torch.from_numpy(np.ones((self.num_actions,))).float().to(device)
        self.action_min = -self.action_max.detach()
        self.action_range = (self.action_max - self.action_min).detach()
        self.action_parameter_max_numpy = np.concatenate([self.action_space[1][i][1] for i in range(self.num_actions)]).ravel()
        self.action_parameter_min_numpy = np.concatenate([self.action_space[1][i][0] for i in range(self.num_actions)]).ravel()
        self.action_parameter_range_numpy = (self.action_parameter_max_numpy - self.action_parameter_min_numpy)
        self.action_parameter_max = torch.from_numpy(self.action_parameter_max_numpy).float().to(device)
        self.action_parameter_min = torch.from_numpy(self.action_parameter_min_numpy).float().to(device)
        self.action_parameter_range = torch.from_numpy(self.action_parameter_range_numpy).float().to(device)
        self.epsilon = epsilon_initial
        self.epsilon_initial = epsilon_initial
        self.epsilon_final = epsilon_final
        self.epsilon_steps = epsilon_steps
        self.indexed = indexed
        self.weighted = weighted
        self.average = average
        self.random_weighted = random_weighted
        assert (weighted ^ average ^ random_weighted) or not (weighted or average or random_weighted)
        
        self.action_parameter_offsets = self.action_parameter_sizes.cumsum()
        self.action_parameter_offsets = np.insert(self.action_parameter_offsets, 0, 0)

        self.batch_size = batch_size
        self.gamma = gamma
        self.replay_memory_size = replay_memory_size
        self.initial_memory_threshold = initial_memory_threshold
        self.learning_rate_actor = learning_rate_actor
        self.learning_rate_actor_param = learning_rate_actor_param
        self.inverting_gradients = inverting_gradients
        self.tau_actor = tau_actor
        self.tau_actor_param = tau_actor_param
        self._step = 0
        self._episode = 0
        self.updates = 0
        self.clip_grad = clip_grad
        self.zero_index_gradients = zero_index_gradients

        self.np_random = None
        self.seed = seed
        self._seed(seed)
        
        self.use_ornstein_noise = use_ornstein_noise
        self.noise = OrnsteinUhlenbeckActionNoise(self.action_parameter_size, random_machine=self.np_random, mu=0., theta=0.15, sigma=0.0001)

        self.replay_memory = Memory(replay_memory_size, (s_dim,), (1+self.action_parameter_size,), next_actions=False)
        self.actor = actor_class(s_dim, self.num_actions, self.action_parameter_size, **actor_kwargs).to(device)
        self.actor_target = actor_class(s_dim, self.num_actions, self.action_parameter_size, **actor_kwargs).to(device)
        hard_update_target_network(self.actor, self.actor_target)
        self.actor_target.eval()
        self.actor_param = actor_param_class(s_dim, self.num_actions, self.action_parameter_size, **actor_param_kwargs).to(device)
        self.actor_param_target = actor_param_class(s_dim, self.num_actions, self.action_parameter_size, **actor_param_kwargs).to(device)
        hard_update_target_network(self.actor_param, self.actor_param_target)
        self.actor_param_target.eval()
        self.loss_func = loss_func

        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=self.learning_rate_actor)
        self.actor_param_optimiser = optim.Adam(self.actor_param.parameters(), lr=self.learning_rate_actor_param)

    def __str__(self):
        desc = super().__str__() + "\n"
        desc += "Actor Network {}\n".format(self.actor) + \
                "Param Network {}\n".format(self.actor_param) + \
                "Actor Alpha: {}\n".format(self.learning_rate_actor) + \
                "Actor Param Alpha: {}\n".format(self.learning_rate_actor_param) + \
                "Gamma: {}\n".format(self.gamma) + \
                "Tau (actor): {}\n".format(self.tau_actor) + \
                "Tau (actor-params): {}\n".format(self.tau_actor_param) + \
                "Inverting Gradients: {}\n".format(self.inverting_gradients) + \
                "Replay Memory: {}\n".format(self.replay_memory_size) + \
                "Batch Size: {}\n".format(self.batch_size) + \
                "Initial memory: {}\n".format(self.initial_memory_threshold) + \
                "epsilon_initial: {}\n".format(self.epsilon_initial) + \
                "epsilon_final: {}\n".format(self.epsilon_final) + \
                "epsilon_steps: {}\n".format(self.epsilon_steps) + \
                "Clip Grad: {}\n".format(self.clip_grad) + \
                "Ornstein Noise?: {}\n".format(self.use_ornstein_noise) + \
                "Zero Index Grads?: {}\n".format(self.zero_index_gradients) + \
                "Seed: {}\n".format(self.seed)
        return desc
    
    def set_action_parameter_passthrough_weights(self, initial_weights, initial_bias=None):
        passthrough_layer = self.actor_param.action_parameters_passthrough_layer
        assert initial_weights.shape == passthrough_layer.weight.data.size()
        passthrough_layer.weight.data = torch.Tensor(initial_weights).float().to(self.device)
        if initial_bias is not None:
            assert initial_bias.shape == passthrough_layer.bias.data.size()
            passthrough_layer.bias.data = torch.Tensor(initial_bias).float().to(self.device)
        passthrough_layer.requires_grad = False
        passthrough_layer.weight.requires_grad = False
        passthrough_layer.bias.requires_grad = False
        hard_update_target_network(self.actor_param, self.actor_param_target)

    def _seed(self, seed=None):
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        self.np_random = np.random.RandomState(seed=seed)
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == torch.device("cuda"):
                torch.cuda.manual_seed(seed)

    def start_episode(self):
        pass

    def end_episode(self):
        self._episode += 1
        ep = self._episode
        if ep < self.epsilon_steps:
            self.epsilon = self.epsilon_initial - (self.epsilon_initial - self.epsilon_final) * (ep / self.epsilon_steps)
        else:
            self.epsilon = self.epsilon_final
            
    def act(self, state):
        with torch.no_grad():
            state = torch.from_numpy(state).to(self.device)
            all_action_parameters = self.actor_param.forward(state)
            rnd = self.np_random.uniform()
            if rnd < self.epsilon:
                action = self.np_random.choice(self.num_actions)
                if not self.use_ornstein_noise:
                    all_action_parameters = torch.from_numpy(np.random.uniform(self.action_parameter_min_numpy, self.action_parameter_max_numpy))
            else:
                Q_a = self.actor.forward(state.unsqueeze(0), all_action_parameters.unsqueeze(0))
                Q_a = Q_a.detach().cpu().data.numpy()
                action = np.argmax(Q_a)
                
            all_action_parameters = all_action_parameters.cpu().data.numpy()
            if self.use_ornstein_noise and self.noise is not None:
                all_action_parameters[action*self.nUE:(action+1)*self.nUE] = all_action_parameters[action*self.nUE:(action+1)*self.nUE] + self.noise.sample()[action*self.nUE:(action+1)*self.nUE]
                
            action_parameters = all_action_parameters.reshape(self.num_actions, self.nUE)[action,:]
            
        return action, action_parameters, all_action_parameters
    
    def _act(self, state):
        with torch.no_grad():
            state = torch.from_numpy(state).to(self.device)
            all_action_parameters = self.actor_param.forward(state)
            Q_a = self.actor.forward(state.unsqueeze(0), all_action_parameters.unsqueeze(0))
            Q_a = Q_a.detach().cpu().data.numpy()
            action = np.argmax(Q_a)
            all_action_parameters = all_action_parameters.cpu().data.numpy()
            action_parameters = all_action_parameters.reshape(self.num_actions, self.nUE)[action,:]
        return action, action_parameters, all_action_parameters

    def _zero_index_gradients(self, grad, batch_action_indices, inplace=True):
        assert grad.shape[0] == batch_action_indices.shape[0]
        grad = grad.cpu()
        if not inplace:
            grad = grad.clone()
        with torch.no_grad():
            ind = torch.zeros(self.action_parameter_size, dtype=torch.long)
            for a in range(self.num_actions):
                ind[self.action_parameter_offsets[a]:self.action_parameter_offsets[a+1]] = a
            ind_tile = ind.repeat(self.batch_size, 1).to(self.device)
            actual_index = ind_tile != batch_action_indices[:, np.newaxis]
            grad[actual_index] = 0.
        return grad

    def _invert_gradients(self, grad, vals, grad_type, inplace=True):
        if grad_type == "actions":
            max_p = self.action_max
            min_p = self.action_min
            rnge = self.action_range
        elif grad_type == "action_parameters":
            max_p = self.action_parameter_max
            min_p = self.action_parameter_min
            rnge = self.action_parameter_range
        else:
            raise ValueError("Unhandled grad_type: '"+str(grad_type) + "'")

        max_p = max_p.cpu()
        min_p = min_p.cpu()
        rnge = rnge.cpu()
        grad = grad.cpu()
        vals = vals.cpu()
        assert grad.shape == vals.shape
        if not inplace:
            grad = grad.clone()
        with torch.no_grad():
            index = grad > 0
            grad[index] *= (index.float() * (max_p - vals) / rnge)[index]
            grad[~index] *= ((~index).float() * (vals - min_p) / rnge)[~index]
        return grad

    def step(self, state, action, reward, next_state, next_action, terminal):
        act, all_action_parameters = action
        self._step += 1
        self._add_sample(state, np.concatenate(([act], all_action_parameters)).ravel(), reward, next_state, np.concatenate(([next_action[0]], next_action[1])).ravel(), terminal=terminal)
        if self._step >= self.batch_size and self._step >= self.initial_memory_threshold:
            self._optimize_td_loss()
            self.updates += 1

    def _add_sample(self, state, action, reward, next_state, next_action, terminal):
        assert len(action) == 1 + self.action_parameter_size
        self.replay_memory.append(state, action, reward, next_state, terminal=terminal)

    def _optimize_td_loss(self):
        if self._step < self.batch_size or self._step < self.initial_memory_threshold:
            return
        states, actions, rewards, next_states, terminals = self.replay_memory.sample(self.batch_size, random_machine=self.np_random)
        states = torch.from_numpy(states).to(self.device)
        actions_combined = torch.from_numpy(actions).to(self.device)
        actions = actions_combined[:, 0].long()
        action_parameters = actions_combined[:, 1:]
        rewards = torch.from_numpy(rewards).to(self.device).squeeze()
        next_states = torch.from_numpy(next_states).to(self.device)
        terminals = torch.from_numpy(terminals).to(self.device).squeeze()
        
        with torch.no_grad():
            pred_next_action_parameters = self.actor_param_target.forward(next_states)
            pred_Q_a = self.actor_target(next_states, pred_next_action_parameters)
            Qprime = torch.max(pred_Q_a, 1, keepdim=True)[0].squeeze()
            target = rewards + (1 - terminals) * self.gamma * Qprime

        q_values = self.actor(states, action_parameters)
        y_predicted = q_values.gather(1, actions.view(-1, 1)).squeeze()
        y_expected = target
        loss_Q = self.loss_func(y_predicted, y_expected)
        self.actor_optimiser.zero_grad()
        loss_Q.backward()
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip_grad)
        self.actor_optimiser.step()
        
        with torch.no_grad():
            action_params = self.actor_param(states)
        action_params.requires_grad = True
        assert (self.weighted ^ self.average ^ self.random_weighted) or not (self.weighted or self.average or self.random_weighted)
        Q = self.actor(states, action_params)
        Q_val = Q
        if self.weighted:
            counts = Counter(actions.cpu().numpy())
            weights = torch.from_numpy(np.array([counts[a] / actions.shape[0] for a in range(self.num_actions)])).float().to(self.device)
            Q_val = weights * Q
        elif self.average:
            Q_val = Q / self.num_actions
        elif self.random_weighted:
            weights = np.random.uniform(0, 1., self.num_actions)
            weights /= np.linalg.norm(weights)
            weights = torch.from_numpy(weights).float().to(self.device)
            Q_val = weights * Q
        if self.indexed:
            Q_indexed = Q_val.gather(1, actions.unsqueeze(1))
            Q_loss = torch.mean(Q_indexed)
        else:
            Q_loss = torch.mean(torch.sum(Q_val, 1))
        self.actor.zero_grad()
        Q_loss.backward()
        from copy import deepcopy
        delta_a = deepcopy(action_params.grad.data)
        action_params = self.actor_param(Variable(states))
        delta_a[:] = self._invert_gradients(delta_a, action_params, grad_type="action_parameters", inplace=True)
        if self.zero_index_gradients:
            delta_a[:] = self._zero_index_gradients(delta_a, batch_action_indices=actions, inplace=True)
        out = -torch.mul(delta_a, action_params)
        self.actor_param.zero_grad()
        out.backward(torch.ones(out.shape).to(self.device))
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.actor_param.parameters(), self.clip_grad)
        self.actor_param_optimiser.step()
        
        soft_update_target_network(self.actor, self.actor_target, self.tau_actor)
        soft_update_target_network(self.actor_param, self.actor_param_target, self.tau_actor_param)

    def save_models(self, prefix):
        torch.save(self.actor.state_dict(), prefix + '_actor.pt')
        torch.save(self.actor_param.state_dict(), prefix + '_actor_param.pt')
        print('Models saved successfully')

    def load_models(self, prefix):
        self.actor.load_state_dict(torch.load(prefix + '_actor.pt', map_location='cpu'))
        self.actor_param.load_state_dict(torch.load(prefix + '_actor_param.pt', map_location='cpu'))
        print('Models loaded successfully')     


if __name__ == '__main__':
    batch_size = 128
    initial_memory_threshold = 128
    replay_memory_size = 20000
    epsilon_initial = 1
    epsilon_steps = 1000
    epsilon_final = 0.01
    gamma = 0.95
    clip_grad = 1
    use_ornstein_noise = False
    inverting_gradients = True
    seed = 0
    save_freq = 100
    learning_rate_actor_param = 0.00001
    tau_actor_param = 0.001
    average = False
    weighted = False
    random_weighted = False
    indexed = False
    zero_index_gradients = False
    tau_actor = 0.1
    learning_rate_actor = 0.00001
    action_input_layer = 0
    
    dic_info_key = ['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference','Backhaul Difference','SINRdb','QoS Difference','Throughput']
    dic_info = {key_dic_info:{term: [] for term in dic_info_key} for key_dic_info in ['1','2','3','4','5']}
    dic_info_no_back = {key_dic_info:{term: [] for term in dic_info_key} for key_dic_info in ['1','2','3','4','5']}
    dic_info_ori_key = ['Energy Efficiency','Backhaul Cost','QoS Good', 'QoS Gurantee', 'QoS Bad','System Throughput','QoS Squared Difference']
    dic_info_ori = {key_dic_info:{term: [] for term in dic_info_ori_key} for key_dic_info in ['1','2','3','4','5']}
    dic_info_ori_no_back = {key_dic_info:{term: [] for term in dic_info_ori_key} for key_dic_info in ['1','2','3','4','5']}
    a_info = {'c':[],'P':[]}
    dic_store = {'a':[],'ddpg_s':[],'r':[],'dqn_s':[],'dqn_Q':[]}
    dic_NN_output = {'actor':[],'critic':[],'dqn_q_eval':[],'dqn_q_target':[]}
    num_back = 0
    debug_QoSr = {i:[] for i in ['1','2','3','4','5']}
    debug_PNN = []
    debug_backhaul = []
    debug_BSbackhaul = []
    debug_channel_episode = []
    debug_episode_back = []
    debug_s = []
    
    scale_actions = True
    initialise_params = False
    MAXepisode = 10
    MAXepisode_train = 1000
    MAXstep = 100
    realization = 100
    title = "PDQN1"
    n_baseline = 5
    load_dir = "results_PDQN_5v3/PDQN_cc_s11_r11_0dB_N3_10"
    load_num = "_done"
    
    layers_actor = [512,128,16]
    actor_kwargs = {'hidden_layers': layers_actor, 'output_layer_init_std': 1e-5,'action_input_layer': action_input_layer,'activation': "relu"}
    layers_actor_param = [256]
    actor_param_kwargs = {'hidden_layers': layers_actor_param, 'output_layer_init_std': 1e-5,'squashing_function': False,'activation': "relu"}
    name = 'mean_std_cc_ct_0dB_s11_nv51_nobackhaul_new_N3_SBS3_UE5_3v3.csv'
    scenario_name = 'EnvInfo_3'
    lambda1 = 0.43
    lambda2 = 0.16
    lambda3 = 0
    result_save = load_dir + '/test_testChannel_block_fading'
    
    env = env_PowerAllocation(lambda1=lambda1, lambda2=lambda2, lambda3=lambda3, MAXepisode=MAXepisode, n_baseline=n_baseline)
    env.load(name=scenario_name)
    env.mean_std(10**5, False, name)
    num_actions = env.action_space[0]
    s_dim = env.nUE
    
    agent_class = PDQNAgent
    agent = agent_class(s_dim=s_dim, action_space=env.action_space, nUE=env.nUE,
                        batch_size=batch_size, learning_rate_actor=learning_rate_actor, learning_rate_actor_param=learning_rate_actor_param,
                        epsilon_steps=epsilon_steps, epsilon_final=epsilon_final, gamma=gamma,
                        clip_grad=clip_grad, indexed=indexed, average=average,
                        random_weighted=random_weighted, tau_actor=tau_actor, weighted=weighted,
                        tau_actor_param=tau_actor_param, initial_memory_threshold=initial_memory_threshold,
                        use_ornstein_noise=use_ornstein_noise, replay_memory_size=replay_memory_size, inverting_gradients=inverting_gradients,
                        actor_kwargs=actor_kwargs, actor_param_kwargs=actor_param_kwargs,
                        zero_index_gradients=zero_index_gradients, seed=seed)

    # Load model AFTER agent creation
    agent.load_models(prefix=os.path.join(load_dir, load_num))
    
    start_time = time.time()
    total_step = 0
    done1 = True
    s = env.reset()
    s = np.asarray(list(s), dtype=np.float32)
    for episode in range(MAXepisode):
        print(episode, 'episode-----------')
    
        for timestep in range(MAXstep):
            total_step = total_step + 1
            print('Iteration '+str(total_step)+'=======================================')
            c1, PNN1, all_action_parameters = agent._act(s)
            P1 = t.p_normalize(env.P_Max_SBS, PNN1)
            info1, lis_info1, s_, info_ori1, done1, debug_info1, QoS_R1 = env.step(c1, P1, False, True, '1', episode, timestep)
            debug_QoSr['1'].append(QoS_R1)
            s_ = np.asarray(list(s_), dtype=np.float32)
            R1, Energy_Efficiency1, Backhaul_cost1, QoS_good1, QoS_gurantee1, QoS_bad1, sum_c_Throughput1, QoS_squaredD1, = info1  
            Energy_Efficiency_ori1, Backhaul_cost_ori1, QoS_good_ori1, QoS_gurantee_ori1, QoS_bad_ori1, sum_c_Throughput_ori1, QoS_squaredD1_ori1 = info_ori1
            Backhaul_difference1, SINRdb1, QoS_difference1, c_Throughput_ori1 = lis_info1
            Throughput_SBS_threshold, Throughput_BS = debug_info1
            debug_backhaul.append(Throughput_SBS_threshold)
            debug_BSbackhaul.append(Throughput_BS)
            
            c2 = int(env.baseline1())
            a2 = env.randomP(c2, True)
            info2, lis_info2, _, info_ori2, _, _, QoS_R2 = env.step(c2, a2, True, False, '2', episode, timestep)
            debug_QoSr['2'].append(QoS_R2)
            
            c3 = int(env.baseline2())
            a3 = env.randomP(c2, True)
            info3, lis_info3, _, info_ori3, _, _, QoS_R3 = env.step(c3, a3, True, False, '3', episode, timestep)
            debug_QoSr['3'].append(QoS_R3)
            
            c4 = copy.deepcopy(c1)
            a4 = env.randomP(c4, False)
            info4, lis_info4, _, info_ori4, _, _, QoS_R4 = env.step(c4, a4, False, False, '4', episode, timestep) 
            debug_QoSr['4'].append(QoS_R4)
            
            a5 = copy.deepcopy(P1)
            c5 = env.randomC(a5)
            info5, lis_info5, _, info_ori5, _, _, QoS_R5 = env.step(c5, a5, True, False, '5', episode, timestep) 
            debug_QoSr['5'].append(QoS_R5)
            
            key_info = ['R', 'Energy Efficiency', 'Backhaul Cost', 'QoS Good', 'QoS Gurantee', 'QoS Bad', 'System Throughput', 'QoS Squared Difference']           
            key_info_lis = ['Backhaul Difference', 'SINRdb', 'QoS Difference', 'Throughput']
            
            dic_info = t.test_inst_info(dic_info, (key_info, key_info_lis), ((info1, info2, info3, info4, info5), (lis_info1, lis_info2, lis_info3, lis_info4, lis_info5)), 1)
            dic_info_ori = t.test_inst_info(dic_info_ori, dic_info_ori_key, (info_ori1, info_ori2, info_ori3, info_ori4, info_ori5), 0)
          
            t.test_print_info(((env.UE2TP[c1], P1), (env.ori_UE2TP[c2], a2), (env.ori_UE2TP[c3], a3), (env.UE2TP[c4], a4), (env.ori_UE2TP[c5], a5)), s)
            a_info['c'].append(env.UE2TP[c1])
            a_info['P'].append(10*np.log10(P1*1000))
            
            s = s_
            
            if done1:
                num_back = num_back + 1
                debug_episode_back.append(episode)
                print('violate backhaul')               
            else:
                dic_info_no_back = t.test_inst_info(dic_info_no_back, (key_info, key_info_lis), ((info1, info2, info3, info4, info5), (lis_info1, lis_info2, lis_info3, lis_info4, lis_info5)), 1)
                dic_info_ori_no_back = t.test_inst_info(dic_info_ori_no_back, dic_info_ori_key, (info_ori1, info_ori2, info_ori3, info_ori4, info_ori5), 0)

            
    end_time = time.time()
    print('num_back=', num_back, '/', total_step, ' ', num_back/total_step*100, '%')
    print("Training took %.2f seconds" % (end_time - start_time))
    for i in debug_QoSr:
            num_QoS = sum([1 for k in debug_QoSr[i] if k==1])
            print('[', i, ']satify Qos', num_QoS, '/', total_step, ' ', num_QoS/total_step*100, '%')
    
    
    # 7) Average per realization steps and Save --------------------------------
    key_avg = ['R','Energy Efficiency','Backhaul Cost','QoS Good','QoS Gurantee','QoS Bad','System Throughput','QoS Squared Difference']
    dic_avg_info = t.test_avg_info(dic_info, key_avg, realization)
    t.test_plot_avg(dic_avg_info, key_avg, realization, 'normalize', result_save)
    #---------------------------------------------------------------------------  
    dic_avg_info_ori = t.test_avg_info(dic_info_ori, dic_info_ori_key, realization)
    t.test_plot_avg(dic_avg_info_ori, dic_info_ori_key, realization, 'original', result_save)
    #---------------------------------------------------------------------------
    dic_avg_info_ori_no_back = t.test_avg_info(dic_info_ori_no_back, dic_info_ori_key, realization)
    t.test_plot_avg(dic_avg_info_ori_no_back, dic_info_ori_key, realization, 'no_back_original', result_save)
    
    #%%  
    def test_plot_individual(env, dic_info, method_index, key_plot, n, save_dir):    
        nTerm = [env.nSBS, env.nUE, env.nUE, env.nUE]
        title = ['['+method_index+']'+i+' with '+str(n)+' Realizations' for i in key_plot]   
        ylabel = key_plot
        xlabel = 'Training Steps (x'+str(n)+')'   
        label = ['SBS','UE','UE','UE']
        color = ['r','b','g','c','m','y','k','b']
        linestyle = ['-','--',':',':','-']
    
        save = {name:[[] for i in range(num)] for name, num in zip(key_plot, nTerm)}
        save_ori = {name:[[] for i in range(num)] for name, num in zip(key_plot, nTerm)}
        for i, key in enumerate(key_plot):
            difference = dic_info[key]
            temp_list = []
            for y in range(nTerm[i]):
                temp_list.append([difference[x][y] for x in range(len(difference))])
            for length in range(len(temp_list)):
                Bl = [sum(temp_list[length][j*n:(j+1)*n])/n for j in range(int(len(temp_list[length])/n))]
                save[key][length] = Bl
                Bl_ori = [temp_list[length][j*n:(j+1)*n] for j in range(int(len(temp_list[length])/n))]
                for ori in Bl_ori:
                    save_ori[key][length] = save_ori[key][length] + ori
                plt.plot(np.arange(len(Bl)), Bl, label=label[i]+str(length), color=color[length], linestyle=linestyle[0])
    
            plt.legend(loc='upper right')
            plt.title(title[i])
            plt.ylabel(ylabel[i])
            plt.xlabel(xlabel)
            plt.savefig(save_dir+title[i]+'.png')
            plt.show()
        return save, save_ori

    # 8) plot results of each SBS or UE ----------------------------------------
    key_individual = ['Backhaul Difference', 'SINRdb', 'QoS Difference', 'Throughput']
    save = []
    ori_save = []
    for i in ['1','2','3','4','5']:
        save_avg, save_ori = test_plot_individual(env, dic_info[i], i, key_individual, realization, result_save)
        save.append(save_avg)
        ori_save.append(save_ori)
    
    # 9) write info ------------------------------------------------------------
    t.writeCSV(dic_avg_info, dic_avg_info_ori, save, dic_info_ori_key, key_individual, key_avg, result_save, 1)
    t.writeCSV(dic_info, dic_info_ori, ori_save, dic_info_ori_key, key_individual, key_avg, result_save+'_original', 1)
    
    # no_backhaul + original
    t.writeCSV_nobackhaul(dic_info_no_back, dic_avg_info_ori_no_back, dic_info_ori_key, key_avg, result_save+'_original_nobackhaul')
    
    #%% debug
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
    
    # 1) EE    
    debug_dic_info_EE_key = ['System Power','Operational Power','Transmit Power','System Throughput']
    debug_dic_info_EE = {key_dic_info:{name_EE:[] for name_EE in debug_dic_info_EE_key} for key_dic_info in ['1','2','3','4','5']}

    for iMETHOD in ['1','2','3','4','5']:
        for index, nameEE in enumerate(debug_dic_info_EE_key[:3]):
            debug_dic_info_EE[iMETHOD][nameEE] = [episode_EE[index] for episode in range(MAXepisode) for episode_EE in test_debug_system_energy[iMETHOD][str(episode)] ]          
        debug_dic_info_EE[iMETHOD]['System Throughput'] = [episode_EE for episode in range(MAXepisode) for episode_EE in test_debug_system_throughput[iMETHOD][str(episode)]]

    t.writeEE(debug_dic_info_EE, debug_dic_info_EE_key, result_save)
    
    # 2) Interference
    debug_dic_info_I_key = ['Interference','Intra-cluster Interference','Inter-cluster Interference']
    debug_I = {i:{'UE'+str(j):[] for j in range(env.nUE)} for i in debug_dic_info_I_key}
    debug_dic_info_I = {key_dic_info:copy.deepcopy(debug_I) for key_dic_info in ['1','2','3','4','5']}
    
    for index, name_I in enumerate(debug_dic_info_I_key):
        for iUE in ['UE'+str(i) for i in range(env.nUE)]:
            for iMETHOD in [str(k+1) for k in range(5)]:
                debug_dic_info_I[iMETHOD][name_I][iUE] = [episode_I[index] for episode in range(MAXepisode) for episode_I in copy.deepcopy(test_debug_I[iMETHOD][str(episode)][iUE])]

    t.writeI(debug_dic_info_I, debug_dic_info_I_key, env.nUE, result_save)
    
    # 3) action
    debug_dic_info_action_key = ['Association','Power Allocation']
    debug_dic_info_action = {key_dic_info:{name_action:[] for name_action in debug_dic_info_action_key} for key_dic_info in [str(i+1) for i in range(n_baseline)]}

    for iMETHOD in [str(i+1) for i in range(n_baseline)]:
        debug_dic_info_action[iMETHOD]['Association'] = [test_debug_c[iMETHOD][str(episode)] for episode in range(MAXepisode)]
        debug_dic_info_action[iMETHOD]['Power Allocation'] = [test_debug_p[iMETHOD][str(episode)] for episode in range(MAXepisode)]
                          
    t.writeAction(debug_dic_info_action, debug_dic_info_action_key, result_save)