import sys
sys.path.insert(0, r'C:\Users\REACTOR\Downloads\wfeo-traffic-agent-kit-v4\wfeo-traffic-agent-kit-v4\scripts')
from env_wrapper_greenwave_v1_1 import SumoSignalEnv, load_params

params = load_params()
env = SumoSignalEnv(
    r'C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\routes\val_9000.rou.xml',
    seed=9000, net=r'C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\grid2x2.net.xml',
    evp=False, noise_scale=1.0, horizon=3600, hard_end=7200,
    params=params, out=r'C:\Users\REACTOR\Downloads\wfeo-traffic-agent-kit-v4\wfeo-traffic-agent-kit-v4\website_assets\videos\_work_test_debug',
    arm='A0_fixed', sensing_mode='noisy', evp_mode=None, cfg_override=None, supervisor=False,
    measure_co2=True
)
obs = env.reset()
print('Initial t:', env.t)
print('Initial n_veh:', env._n_veh())
done = False
step = 0
while not done and step < 10:
    action = [0, 0, 0, 0]  # dummy action
    obs, reward, done, info = env.step(action)
    step += 1
    print('Step {}: t={}, done={}, n_veh={}'.format(step, env.t, done, info.get("n_veh")))
env.close()
