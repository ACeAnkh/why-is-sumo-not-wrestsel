import sys, os, json, time, traci

# Set SUMO to use GUI
sumo_gui = r"C:\Program Files (x86)\SUMO\bin\sumo-gui.exe"
os.environ["SUMO_BIN_SUMO"] = sumo_gui

sys.path.insert(0, r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy")
from greenwave_deploy import load_controller

print("Loading controller...")
ctl = load_controller(
    r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy\config\default_v2.json",
    r"C:\Users\REACTOR\Downloads\greenwave_v2_rung1_5_ep10_deploy\greenwave_v2_rung1_5_ep10_deploy\weights\best.pt",
    seed=9000, evp=True, 
    net=r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\grid2x2.net.xml",
    route=r"C:\Users\REACTOR\Downloads\greenwave-v1.1-s4b-ep10\sumo_assets\routes\val_9000.rou.xml",
    horizon=3600,
    out=r"C:\Users\REACTOR\Downloads\wfeo-traffic-agent-kit-v4\wfeo-traffic-agent-kit-v4\website_assets\videos\_test_v2_gui2"
)

print("Getting env...")
env = ctl._env()
print("Env obtained, patching reset...")

# Patch reset
original_reset = env.reset
def gui_reset(*args, **kwargs):
    print("gui_reset called")
    if env._started:
        env.close()
    sumo_gui = os.environ.get("SUMO_BIN_SUMO", "sumo-gui")
    cmd = [sumo_gui, "-n", env.net, "-r", env.route, "--seed", str(env.seed),
           "--time-to-teleport", "-1", "--no-step-log", "true", "--no-warnings", "true",
           "--device.emissions.probability", "1" if env.out else "0", "--begin", "0",
           "--start", "--delay", "100"]
    print(f"Starting SUMO: {cmd}")
    traci.start(cmd)
    print("SUMO started")
    env._started = True
    env.t = 0
    # ... (rest of init)
    print("Reset complete")
    return env._obs()
env.reset = gui_reset

print("Calling reset...")
obs = env.reset()
print(f"Reset done, t={env.t}")

# Just run one step
action = ctl.act(env, obs)
obs, reward, done, info = env.step(action)
print(f"Step done, t={env.t}, done={done}")

env.close()
print("Done")
