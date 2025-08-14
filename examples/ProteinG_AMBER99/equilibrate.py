from simtk.openmm import app
import simtk.openmm as mm
from simtk import unit
from sys import stdout
import argparse

gro = app.GromacsGroFile('em.gro') #conf.gro for non-solvated system
top = app.GromacsTopFile('topol.top', periodicBoxVectors=gro.getPeriodicBoxVectors(),includeDir='/nfs/user/pu438moza/miniconda3/share/gromacs')

system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1.2*unit.nanometer, constraints=app.HBonds)

integrator = mm.LangevinIntegrator(690*unit.kelvin, 5.0/unit.picoseconds, 2.0*unit.femtoseconds)

platform = mm.Platform.getPlatformByName('CUDA')
properties = {'CudaPrecision': 'mixed', 'DeviceIndex': '0'}
simulation = app.Simulation(top.topology, system, integrator, platform, properties)
simulation.context.setPositions(gro.positions)

simulation.minimizeEnergy()

simulation.reporters.append(app.PDBReporter('EquilibriumTrajectory.pdb', 50000))
simulation.context.setVelocitiesToTemperature(690*unit.kelvin)
print('Equilibrating...')
simulation.step(500000000)
