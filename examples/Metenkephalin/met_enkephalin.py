import sys
# the mock-0.3.1 dir contains testcase.py, testutils.py & mock.py
sys.path.append('../../')

import pamd
import openmm_pamd
import numpy as np
from simtk import unit
from simtk.openmm import app
from time import time

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads')
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node')

args = parser.parse_args()

REPLICAS = 10000
THREADS = args.threads
REPLICAS_PER_PROCESS = REPLICAS // THREADS
SIM = pamd.Simulation(REPLICAS_PER_PROCESS)
SIM.equilibration_steps = 4375
SIM.simulation_steps_per_temp = 4375
SIM.start_temp = 700 #suitable for realistic FF-parameters but strongly system dependent
SIM.end_temp = 200   #suitable for realistic FF-parameters but strongly system dependent
SIM.set_threads_per_compute_unit(args.nthreads)

class my_sim(openmm_pamd.OpenMM):
    def after_step(self):
        with open("potEnergy{}".format(SIM.rank),"a") as out_file:
            out_file.write("{}\n".format(self.get_potential_energy()))
    def before_sim(self):
        if SIM.rank==0:
            self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print("{}\t{}".format(THREADS, time()-self.initial_time),file=open("runtime{}.dat".format(THREADS),"w"))
        
        
#for i in range(REPLICAS_PER_PROCESS):
#    print('CanonicalHighTempConfigurations/{}.pdb'.format(SIM.get_global_process_from_local_process(i)), flush=True)

SIMULATIONS = np.array([my_sim(SIM.get_global_process_from_local_process(i), openmm_parameters={'input_file':'CanonicalHighTempConfigurations/{}.pdb'.format(SIM.get_global_process_from_local_process(i)), 'force_field':'./ff94.xml', 'collision_rate':1.0/unit.picosecond, 'timestep':0.5*unit.femtosecond}) for i in range(REPLICAS_PER_PROCESS)])

#print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)
