import sys
# the mock-0.3.1 dir contains testcase.py, testutils.py & mock.py
sys.path.append('../../')

import pamd
import openmm_pamd_cuda as openmm_pamd

import numpy as np
from simtk import unit
from simtk.openmm import app, vec3
from time import time

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('-t','--threads', type=int, help='Number of Threads')
parser.add_argument('-n','--nthreads', type=int, help='Number of Threads per Node')
parser.add_argument('-N','--NGPUS', type=int, help='Number of GPUS per Node')

args = parser.parse_args()

REPLICAS = 8192 #16384 #20000
THREADS = args.threads
REPLICAS_PER_PROCESS = REPLICAS // THREADS
SIM = pamd.Simulation(REPLICAS_PER_PROCESS)
SIM.equilibration_steps = 2500
SIM.simulation_steps_per_temp = 2000
SIM.start_temp = 690 #suitable for realistic FF-parameters but strongly system dependent
SIM.end_temp = 270   #suitable for realistic FF-parameters but strongly system dependent
SIM.set_threads_per_compute_unit(args.nthreads)

#from openmmtools import testsystems, cache, states
#from openmmtools.mcmc import MCRotationMove
#from PivotMove import MCPivotMove

gro = app.GromacsGroFile('em.gro') #conf.gro for non-solvated system
top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/home/christiansen/miniconda3/share/gromacs')

system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)

#peptide.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometers, constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=0.0005)

# thermodynamic_state = states.ThermodynamicState(system, 690*unit.kelvin)
# sampler_state = states.SamplerState(peptide.positions)
# num_atoms = peptide.topology.getNumAtoms()
# backbone_atoms = []
# for atom in peptide.topology.atoms():
#     if atom.name in ['C','N','CA']:
#         backbone_atoms.append(atom.index)
#         print(atom.index, atom.name)

# np.random.seed(42)
# app.pdbfile.PDBFile.writeHeader(peptide.topology, file=open("PeptideHighTemp.pdb","w"))
# for i in range(50000):
#     random_pivot_point = backbone_atoms[np.random.randint(0,len(backbone_atoms))] #1 to exclude whole polymer rotation
#     move =  MCPivotMove(atom_subset=slice(random_pivot_point,num_atoms))
#     move.apply(thermodynamic_state, sampler_state)
#     if move.n_accepted == 1:
#         app.pdbfile.PDBFile.writeFile(peptide.topology, sampler_state.positions, file=open("PeptideHighTemp.pdb","a"))
#         print("Accepted")

# sys.exit()

class my_sim(openmm_pamd.OpenMM):
    def after_step(self):
        with open("potEnergy{}".format(SIM.rank),"a") as out_file:
            out_file.write("{}\n".format(self.get_potential_energy()))
    def before_sim(self):
        self.simulation.reporters.append(app.PDBReporter("{}trajectory.pdb".format(self.index), SIM.simulation_steps_per_temp))
        self.simulation.reporters.append(app.StateDataReporter("{}measure.dat".format(self.index), SIM.simulation_steps_per_temp, time=True,step=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,temperature=True, separator='\t'))
        if SIM.rank==0:
            self.initial_time = time()
    def after_sim(self):
        if SIM.rank==0:
            print("{}\t{}".format(THREADS, time()-self.initial_time),file=open("runtime{}_reference.dat".format(THREADS),"w"))
        
SIMULATIONS = [my_sim(SIM, REPLICAS_PER_PROCESS, system)]

print(len(SIMULATIONS),SIM.rank,flush=True)

SIM.run(SIMULATIONS)
