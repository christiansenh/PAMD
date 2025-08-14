import sys
sys.path.append('../../') ## include openmm_pamd and pamd search path!

import pamd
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

import os

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads')
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node')
parser.add_argument('-N','--NGPUS', type=int, help='Number of GPUS per Node')

args = parser.parse_args()
rank = MPI.COMM_WORLD.Get_rank()

REPLICAS = 48*800 #200*48 #20000
COLLISION_RATE=1.0/unit.picosecond
TIMESTEP=2*unit.femtosecond
NUM_EQUIL_STEPS=20000
NUM_SIM_STEPS=8000
START_TEMP=700
END_TEMP=270
OVERLAP=0.9
FOLDER_EQUIL_CONFIGS_AND_PATTERN='/home/sc.uni-leipzig.de/pu438moza/p3ht_md/examples/ProteinG_BetaHairpin/LongerEquilibriumRun/model_{}.pdb'
NUM_EQUIL_CONFIGS=10000


# REPLICAS = 48
# COLLISION_RATE=1.0/unit.picosecond
# TIMESTEP=2*unit.femtosecond
# NUM_EQUIL_STEPS=10
# NUM_SIM_STEPS=40
# START_TEMP=670
# END_TEMP=270
# OVERLAP=0.8
# FOLDER_EQUIL_CONFIGS_AND_PATTERN='/home/sc.uni-leipzig.de/pu438moza/p3ht_md/examples/ProteinG_BetaHairpin/LongerEquilibriumRun/model_{}.pdb'
# NUM_EQUIL_CONFIGS=10000

gro = app.GromacsGroFile('em.gro')
top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/home/christiansen/miniconda3/share/gromacs')

system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)
pdb = app.PDBFile(FOLDER_EQUIL_CONFIGS_AND_PATTERN.format(1)) # get structure from arbitrary 'config' pdb; here first equilibrium config

##Finished with parameters

current_path=os.getcwd()
folder=f"R{REPLICAS}_O{int(OVERLAP*100)}_E{NUM_EQUIL_STEPS}_S{NUM_SIM_STEPS}_t{TIMESTEP/unit.femtosecond}_T{args.threads}"

folder_path=f"{current_path}/{folder}"
try:
    os.mkdir(folder_path)
except FileExistsError:
    print(f"Folder {folder_path} already exists")
    exit(111)
except OSError:
    print (f"Creation of the directory {folder_path} failed")
    exit(112)

replicas_per_process = REPLICAS // args.threads
parameters = {'collision_rate':COLLISION_RATE, 'timestep':TIMESTEP, 'initial_temperature':START_TEMP}
properties = {'CudaPrecision': 'single', 'CudaDeviceIndex': f"{rank%args.NGPUS}"}
integrator = mm.LangevinIntegrator(START_TEMP, parameters['collision_rate'], parameters['timestep'])

sim_platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
simulation.context.setPositions(pdb.positions)
simulation.integrator.setRandomNumberSeed(rank)

chain_topology = app.Topology()
chain_topology._chains.append(pdb.topology._chains[0])

SIM = pamd.Simulation(replicas_per_process, gpu_sim_object=simulation)
SIM.overlap = OVERLAP
SIM.equilibration_steps = NUM_EQUIL_STEPS
SIM.simulation_steps_per_temp = NUM_SIM_STEPS
SIM.start_temp = START_TEMP 
SIM.end_temp = END_TEMP 
SIM.set_threads_per_compute_unit(args.nthreads)

class my_sim(openmm_pamd.OpenMMGPU):
    def after_step(self):
        with open(f"{folder_path}/potEnergy{SIM.rank}","a") as out_file:
            out_file.write(f"{self.get_potential_energy()}\n")

        if self.pdb_reporter_short._nextModel == 0:
            self.pdb_reporter_short._nextModel = 1
            
        app.PDBFile.writeModel(chain_topology, self.state.getPositions()[:256], self.pdb_reporter_short._out, self.pdb_reporter_short._nextModel)
        self.pdb_reporter_short._out.flush()
        self.pdb_reporter_short._nextModel += 1

        self.state_reporter.report(self.simulation,self.state)
    def before_sim(self):
        self.pdb_reporter_short = app.PDBReporter(f"{folder_path}/{self.index}trajectory_short.pdb", SIM.simulation_steps_per_temp)
        self.state_reporter = app.StateDataReporter(f"{folder_path}/{self.index}measure.dat", SIM.simulation_steps_per_temp, time=True,step=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t')
        if SIM.rank==0:
            self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print(f"{args.threads}\t{time()-self.initial_time}",file=open(f"{folder_path}/runtime{args.threads}_reference.dat","w"))
        
SIMULATIONS = np.array([my_sim(SIM.get_global_process_from_local_process(i), openmm_parameters={'input_file':FOLDER_EQUIL_CONFIGS_AND_PATTERN.format(SIM.get_global_process_from_local_process(i)%NUM_EQUIL_CONFIGS), 'collision_rate':parameters['collision_rate'], 'timestep':parameters['timestep'], 'initial_temperature':SIM.start_temp}, platform='CUDA', system=system) for i in range(replicas_per_process)])


print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)
