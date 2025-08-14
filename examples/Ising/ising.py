import sys
sys.path.append('../../')

import pamd
import numpy as np
import ising_pa
from time import time
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads', default = 1)
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node', default= 1)
parser.add_argument('-R','--replicas', type=int, help='Number of replicas', default=100)

args = parser.parse_args()

REPLICAS = args.replicas
THREADS = args.threads
REPLICAS_PER_PROCESS = REPLICAS // THREADS

class my_sim(pamd.Simulation):
    def after_step(self):
        super().after_step()
        for sim in self.simulations:
            self.out_file.write("{}\t{}\t{}\n".format(sim.get_temperature(), sim.get_potential_energy(),sim.get_magnetization()))
    def before_sim(self):
        self.out_file = open("outfile{}".format(SIM.rank),"w")
        if SIM.rank==0:
            self.initial_time = time()
        return super().before_sim()
    def after_sim(self):
        self.out_file.close()
        super().after_sim()
        if SIM.rank==0:
            print("{}\t{}".format(THREADS, time()-self.initial_time),file=open("runtime{}.dat".format(THREADS),"w"))

SIM = my_sim(REPLICAS_PER_PROCESS)
SIM.overlap = 0.8
SIM.equilibration_steps = 0
SIM.simulation_steps_per_temp = 50
SIM.start_temp = 2000 # actually starting at inf but for adaptive temp step to work choose large (finite) temp instead
SIM.end_temp = 1 # well within the ordered phase
SIM.set_threads_per_compute_unit(args.nthreads)
        
        

SIMULATIONS = np.array([ising_pa.Ising(SIM.get_global_process_from_local_process(i)) for i in range(REPLICAS_PER_PROCESS)])

SIM.run(SIMULATIONS)
