import sys
# the mock-0.3.1 dir contains testcase.py, testutils.py & mock.py
sys.path.append('../../')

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

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads')
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node')
parser.add_argument('-N','--NGPUS', type=int, help='Number of GPUS per Node')

args = parser.parse_args()
rank = MPI.COMM_WORLD.Get_rank()

REPLICAS = 48*400 #200*48 #20000
THREADS = args.threads
REPLICAS_PER_PROCESS = REPLICAS // THREADS
parameters = {'collision_rate':1.0/unit.picosecond, 'timestep':2*unit.femtosecond, 'initial_temperature':670}
properties = {'CudaPrecision': 'single', 'CudaDeviceIndex': '{}'.format(rank%args.NGPUS)}

#gro = app.GromacsGroFile('em.gro') #conf.gro for non-solvated system
#top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/home/christiansen/miniconda3/share/gromacs')

desmond_file = app.desmonddmsfile.DesmondDMSFile("replica_exchange_protein_g_replica59-out.cms")
system = desmond_file.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005, OPLS=True)


#system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)
#pdb = app.PDBFile('./EquilibriumRun/model_1.pdb')

integrator = mm.LangevinIntegrator(500, parameters['collision_rate'], parameters['timestep'])

sim_platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
simulation.context.setPositions(pdb.positions)
simulation.integrator.setRandomNumberSeed(rank)

chain_topology = app.Topology()
chain_topology._chains.append(pdb.topology._chains[0])

SIM = pamd.Simulation(REPLICAS_PER_PROCESS, gpu_sim_object=simulation)
SIM.overlap = 0.8
SIM.equilibration_steps = 10000
SIM.simulation_steps_per_temp = 4000
SIM.start_temp = 670 #suitable for realistic FF-parameters but strongly system dependent
SIM.end_temp = 270   #suitable for realistic FF-parameters but strongly system dependent
SIM.set_threads_per_compute_unit(args.nthreads)


class my_sim(openmm_pamd.OpenMMGPU):
    def after_step(self):
        with open("potEnergy{}".format(SIM.rank),"a") as out_file:
            out_file.write("{}\n".format(self.get_potential_energy()))

        if self.pdb_reporter_short._nextModel == 0:
            self.pdb_reporter_short._nextModel = 1
            
        app.PDBFile.writeModel(chain_topology, self.state.getPositions()[:256], self.pdb_reporter_short._out, self.pdb_reporter_short._nextModel)
        self.pdb_reporter_short._out.flush()
        self.pdb_reporter_short._nextModel += 1


        #for atom in self.simulation.topology._chains[0].atoms():
        #    print(atom)        
        ##print_topology = self.simulation.topology
        ##print_topology._chains=1
        #app.PDBFile.writeModel(self.simulation.topology, self.state.getPositions()[:257], self.pdb_reporter._out, self.pdb_reporter._nextModel)
        
        
        #self.pdb_reporter.report(self.simulation,self.state)
        self.state_reporter.report(self.simulation,self.state)
    def before_sim(self):
        #self.pdb_reporter = app.PDBReporter("{}trajectory.pdb".format(self.index), SIM.simulation_steps_per_temp)
        self.pdb_reporter_short = app.PDBReporter("{}trajectory_short.pdb".format(self.index), SIM.simulation_steps_per_temp)
        self.state_reporter = app.StateDataReporter("{}measure.dat".format(self.index), SIM.simulation_steps_per_temp, time=True,step=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t')
        if SIM.rank==0:
            self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print("{}\t{}".format(THREADS, time()-self.initial_time),file=open("runtime{}_reference.dat".format(THREADS),"w"))
        
SIMULATIONS = np.array([my_sim(SIM.get_global_process_from_local_process(i), openmm_parameters={'input_file':'./LongerEquilibriumRun/model_{}.pdb'.format(SIM.get_global_process_from_local_process(i)%10000), 'collision_rate':parameters['collision_rate'], 'timestep':parameters['timestep'], 'initial_temperature':SIM.start_temp}, platform='CUDA', system=system) for i in range(REPLICAS_PER_PROCESS)])

print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)
