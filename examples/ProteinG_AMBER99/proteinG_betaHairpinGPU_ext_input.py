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
import tarfile
import shutil

import socket
print(socket.gethostname())

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads',default=48)
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node',default=8)
parser.add_argument('-N','--NGPUS', type=int, help='Number of GPUS per Node',default=8)
parser.add_argument('-r','--replicas', type=int, help='Number of Replicas Per Thread',default=100)

parser.add_argument('-s','--timestep', type=float, help='Timestep in units of fs', default=2)
parser.add_argument('-c','--collision_rate', type=float, help='Collision Rate of the Langevin Thermostat in 1/ps', default=1)
parser.add_argument('-e','--eq_steps', type=int, help='Number of equilibration steps at highest temperature', default=10000)
parser.add_argument('-i','--sim_steps', type=int, help='Number of simulation steps at every temperature', default=8000)
parser.add_argument('-S','--start_temp', type=float, help='Starting Temperature', default=700)
parser.add_argument('-E','--end_temp', type=float, help='End Temperature', default=270)
parser.add_argument('-O','--overlap', type=float, help='Overlap between energy histograms', default=0.9)
parser.add_argument('-p','--pattern', type=str, help='Path/pattern of equilibrium configuration', default='/work/users/pu438moza/p3ht_md/examples/ProteinG_AMBER99/EquilibriumRun/model_{}.pdb')
parser.add_argument('-P','--num_equil_configs', type=int, help='Number of equilibrium configs', default=10000)


args = parser.parse_args()
rank = MPI.COMM_WORLD.Get_rank()

REPLICAS_PER_PROCESS = args.replicas
THREADS = args.threads
TIMESTEP=args.timestep*unit.femtosecond
NUM_EQUIL_STEPS=args.eq_steps
NUM_SIM_STEPS=args.sim_steps

START_TEMP=args.start_temp
END_TEMP=args.end_temp
COLLISION_RATE=args.collision_rate/unit.picosecond
OVERLAP=args.overlap

FOLDER_EQUIL_CONFIGS_AND_PATTERN=args.pattern
NUM_EQUIL_CONFIGS=args.num_equil_configs

NGPUS = args.NGPUS
NUM_THREADS = args.nthreads

gro = app.GromacsGroFile('em.gro')
top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/home/christiansen/miniconda3/share/gromacs')

system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)
pdb = app.PDBFile(FOLDER_EQUIL_CONFIGS_AND_PATTERN.format(1)) # get structure from arbitrary 'config' pdb; here first equilibrium config

##Finished with parameters

current_path=os.getcwd()
local_path="/scratch/pu438moza/PAMD"
folder=f"R{REPLICAS_PER_PROCESS*THREADS}_O{int(OVERLAP*100)}_E{NUM_EQUIL_STEPS}_S{NUM_SIM_STEPS}_t{TIMESTEP/unit.femtosecond}_T{THREADS}"

folder_path=f"{local_path}/{folder}_RANK{rank}"
shared_path=f"{current_path}/{folder}"

if rank==0:
    try:
        os.makedirs(shared_path)
    except FileExistsError:
        print(f"Folder {shared_path} already exists", flush=True)
        MPI.COMM_WORLD.Abort()
        exit(111)
    except OSError:
        print (f"Creation of the directory {shared_path} failed", flush=True)
        MPI.COMM_WORLD.Abort()
        exit(112)

try:
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path)
except FileExistsError:
    print(f"Folder {folder_path} already exists", flush=True)
    MPI.COMM_WORLD.Abort()
    exit(111)
except OSError:
    print (f"Creation of the directory {folder_path} failed", flush=True)
    MPI.COMM_WORLD.Abort()
    exit(112)

MPI.COMM_WORLD.Barrier()

parameters = {'collision_rate':COLLISION_RATE, 'timestep':TIMESTEP, 'initial_temperature':START_TEMP}
properties = {'CudaPrecision': 'single', 'CudaDeviceIndex': f"{rank%NGPUS}"}
integrator = mm.LangevinIntegrator(START_TEMP, parameters['collision_rate'], parameters['timestep'])

sim_platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
simulation.context.setPositions(pdb.positions)
simulation.integrator.setRandomNumberSeed(rank)

chain_topology = app.Topology()
chain_topology._chains.append(pdb.topology._chains[0])

SIM = pamd.Simulation(REPLICAS_PER_PROCESS, gpu_sim_object=simulation)
SIM.overlap = OVERLAP
SIM.equilibration_steps = NUM_EQUIL_STEPS
SIM.simulation_steps_per_temp = NUM_SIM_STEPS
SIM.start_temp = START_TEMP 
SIM.end_temp = END_TEMP 
SIM.set_threads_per_compute_unit(NUM_THREADS)

class my_sim(openmm_pamd.OpenMMGPU):
    def after_step(self):
        #with open(f"{folder_path}/potEnergy{SIM.rank}_{self.sim_temp}.dat","a") as out_file:
            #out_file.write(f"{self.get_potential_energy()}\n")

        #if self.pdb_reporter_short._nextModel == 0:
            #self.pdb_reporter_short._nextModel = 1

        with open(f"{folder_path}/config{SIM.rank}_{SIM.sim_temp}.pdb","a") as out_file:
            app.PDBFile.writeModel(chain_topology, self.state.getPositions()[:256], out_file, self.index)
        with open(f"{folder_path}/measure{SIM.rank}_{SIM.sim_temp}.dat","a") as out_file:
            state_reporter = app.StateDataReporter(out_file, SIM.simulation_steps_per_temp, time=True,step=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t')            
            state_reporter.report(self.simulation,self.state)
    def before_sim(self):
        if SIM.rank==0:
            self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print(f"{THREADS}\t{time()-self.initial_time}",file=open(f"{folder_path}/runtime{THREADS}_reference.dat","w"))
        
SIMULATIONS = np.array([my_sim(SIM.get_global_process_from_local_process(i), openmm_parameters={'input_file':FOLDER_EQUIL_CONFIGS_AND_PATTERN.format(SIM.get_global_process_from_local_process(i)%NUM_EQUIL_CONFIGS), 'collision_rate':parameters['collision_rate'], 'timestep':parameters['timestep'], 'initial_temperature':SIM.start_temp}, platform='CUDA', system=system) for i in range(REPLICAS_PER_PROCESS)])


print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)

tar_file_name=f"{local_path}/{folder}_{rank}.tgz"
with tarfile.open(tar_file_name, "w:gz") as tar:
        tar.add(folder_path)

shutil.copy(tar_file_name,f"{shared_path}/{folder}_{rank}.tgz")
