import sys
# the mock-0.3.1 dir contains testcase.py, testutils.py & mock.py
sys.path.append('../../')

import ptmd
import openmm_pamd

import numpy as np
from simtk import unit
from simtk.openmm import app, vec3
from time import time
from mpi4py import MPI

import argparse

from simtk.openmm import app
import simtk.openmm as mm
from simtk import unit

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads')
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node')
parser.add_argument('-N','--NGPUS', type=int, help='Number of GPUS per Node')

args = parser.parse_args()
rank = MPI.COMM_WORLD.Get_rank()

THREADS = args.threads
TEMPERATURES = [i*25+150 for i in range(1,9)]

parameters = {'collision_rate':1.0/unit.picosecond, 'timestep':0.5*unit.femtosecond, 'initial_temperature':200}
properties = {}
properties = {'CudaPrecision': 'mixed', 'CudaDeviceIndex': '{}'.format(0)}
# rank%args.NGPUS)}

gro = app.GromacsGroFile('em.gro') #conf.gro for non-solvated system
top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/home/christiansen/miniconda3/share/gromacs')

system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)
pdb = app.PDBFile('./EquilibriumRun/model_1.pdb')

integrator = mm.LangevinIntegrator(200, parameters['collision_rate'], parameters['timestep'])

# sim_platform = mm.Platform.getPlatformByName("Reference")
sim_platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
simulation.context.setPositions(pdb.positions)
simulation.integrator.setRandomNumberSeed(rank)

SIM = ptmd.Simulation(TEMPERATURES, gpu_sim_object=simulation)
SIM.equilibration_steps = 25000
SIM.simulation_steps_per_temp = 20000

class my_sim(openmm_pamd.OpenMMGPU):
    # def after_step(self):
    #     with open("potEnergy{}".format(SIM.rank),"a") as out_file:
    #         out_file.write("{}\n".format(self.get_potential_energy()))
    #     self.pdb_reporter.report(self.simulation,self.state)
    #     self.state_reporter.report(self.simulation,self.state)
    def before_sim(self):
    #     self.pdb_reporter = app.PDBReporter("{}trajectory.pdb".format(self.index), SIM.simulation_steps_per_temp)
    #     self.state_reporter = app.StateDataReporter("{}measure.dat".format(self.index), SIM.simulation_steps_per_temp, time=True,step=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t')
        if SIM.rank==0:
           self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print("{}\t{}".format(THREADS, time()-self.initial_time),file=open("runtime{}_reference.dat".format(THREADS),"w"))
        
SIMULATIONS = np.array([my_sim(i, openmm_parameters={'input_file':'./EquilibriumRun/model_1.pdb', 'collision_rate':parameters['collision_rate'], 'timestep':parameters['timestep'], 'initial_temperature':parameters['initial_temperature']}, platform='CUDA', system=system) for i in range(int(len(TEMPERATURES)/THREADS))])

print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)
