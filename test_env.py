import numpy as np
from env import env_PowerAllocation

def test_environment():
    print("1. Initializing environment...")
    # Initialize with lambda1=0.43, lambda2=0.16 (as per paper)
    env = env_PowerAllocation(lambda1=0.43, lambda2=0.16)
    
    print("2. Loading Network Geometry...")
    # Replace 'EnvInfo_3' with your actual geometry CSV filename (without .csv)
    env.load(name='EnvInfo_3') 
    
    print("3. Loading Mean/Std normalization...")
    # Replace this with your actual mean/std CSV filename (without .csv)
    # cflage=False means it reads from the CSV instead of calculating
    env.mean_std(n=0, cflage=False, name='mean_std_cc_ct_0dB_s11_nv51_nobackhaul_new_N3_SBS3_UE5_3v3.csv')
    
    print("4. Generating Channel (Path Loss)...")
    env.channel()
    
    print("--- ENVIRONMENT DIAGNOSTICS ---")
    print(f"Total UE (nUE): {env.nUE}")
    print(f"Total SBS (nSBS): {env.nSBS}")
    print(f"Total Valid Actions (sizeTable): {env.sizeTable}")
    print(f"Action dimension (a_dim): {env.a_dim}")
    
    # Test a random step
    print("\n5. Testing step_train()...")
    
    # Choose random valid action and random power
    chosen_c = np.random.randint(0, env.sizeTable)
    P = np.random.uniform(0, env.P_Max_SBS, env.nUE)
    
    print(f"Chosen Action Index: {chosen_c}")
    print(f"Power Array (P): {P}")
    
    # Call step_train
    # f_ori_c=False (use filtered table), f_subc=True (randomize subchannels), f_debug=False
    info, info_lis, next_state, info_ori, done, debug_info, QoS_R = env.step_train(
        chosen_c=chosen_c, 
        P=P, 
        f_ori_c=False, 
        f_subc=True, 
        f_debug=False, 
        episode=0, 
        timestep=0
    )
    
    print("\n--- STEP RESULTS ---")
    print(f"Next State (s_): {next_state}")
    print(f"Length of Next State: {len(next_state)}  <-- THIS is our true state dimension")
    print(f"Done (Backhaul Violated?): {done}")
    print(f"QoS Requirement Met (1=Yes): {QoS_R}")
    
    # Unpack 'info' tuple
    R, Energy_Efficiency, Backhaul_cost, QoS_good, QoS_gurantee, QoS_bad, sum_Throughput, QoS_squaredD = info
    print(f"\nReward: {R:.4f}")
    print(f"Standardized Energy Efficiency: {Energy_Efficiency:.4f}")
    print(f"Standardized QoS Penalty: {QoS_squaredD:.4f}")

if __name__ == '__main__':
    test_environment()