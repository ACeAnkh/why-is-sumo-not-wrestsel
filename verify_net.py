import traci
cmd = ["sumo", "-n", "member1_sim_shield/sumo_env/organic/organic2x2_actuated.net.xml",
       "-r", "member1_sim_shield/sumo_env/organic/organic2x2_routes.rou.xml",
       "--seed", "9000", "--time-to-teleport", "-1", "--no-step-log", "true",
       "--no-warnings", "true"]
traci.start(cmd)
print("tlIds:", traci.trafficlight.getIDList())
print("logics:", [(tl, traci.trafficlight.getAllProgramLogics(tl)[0].type,
               len(traci.trafficlight.getAllProgramLogics(tl)[0].phases))
              for tl in traci.trafficlight.getIDList()])
detectors = list(traci.lanearea.getIDList())
print("detectors:", len(detectors), detectors[:5])
traci.simulationStep()
print("sample detector veh count:", traci.lanearea.getLastStepVehicleNumber(detectors[0]))
traci.close()
print("OK net loads")
