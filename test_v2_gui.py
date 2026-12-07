import sys, os, time, traci

# Set SUMO to use GUI before importing
sumo_gui = r"C:\Program Files (x86)\SUMO\bin\sumo-gui.exe"
os.environ["SUMO_BIN_SUMO"] = sumo_gui

print("Loading V2 controller...")
sys.path.insert(0, r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy")
from greenwave_deploy import load_controller

ctl = load_controller(
    r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy\config\default_v2.json",
    r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy\weights\best.pt",
    seed=9000, evp=True, 
    net=r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\grid2x2.net.xml",
    route=r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\routes\val_9000.rou.xml",
    horizon=3600,
    out=r"C:\Users\REACTOR\Downloads\wfeo-traffic-agent-kit-v4\wfeo-traffic-agent-kit-v4\website_assets\videos\_test_v2_gui"
)

print("Creating env...")
env = ctl._env()
print("Env created, calling reset()...")
sys.stdout.flush()
obs = env.reset()
print('Initial t:', env.t)
sys.stdout.flush()

print("Done with reset, running one step...")
action = ctl.act(env, obs)
obs, reward, done, info = env.step(action)
print(f'Step 0: t={env.t}, done={done}')
sys.stdout.flush()

print("Closing env...")
env.close()
print('Done')
