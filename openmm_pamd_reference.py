from simtk.openmm import app
import simtk.openmm as mm
from simtk import unit
from mpi4py import MPI

class OpenMM:
    def __init__(self, index, openmm_parameters=None):
        self.index = index
        #print("Init started", index, flush=True)
        self.openmm_parameters = {'input_file':'input.pdb', 'force_field':'amber14-all.xml', 'water_model':'amber14/tip3pfb.xml', 'collision_rate':1.0/unit.picosecond, 'timestep':1.0*unit.femtosecond}

        if openmm_parameters:
            self.openmm_parameters = openmm_parameters

        self.pdb = app.PDBFile(self.openmm_parameters['input_file'])
        if 'water_model' in self.openmm_parameters:
            self.forcefield = app.ForceField(self.openmm_parameters['force_field'], self.openmm_parameters['water_model'])
        else:
            self.forcefield = app.ForceField(self.openmm_parameters['force_field'])
        self.system = self.forcefield.createSystem(self.pdb.topology, constraints=None)
        #print("System created", index, flush=True)
        
        self.integrator = mm.LangevinIntegrator(500, self.openmm_parameters['collision_rate'], self.openmm_parameters['timestep'])
        self.integrator.setRandomNumberSeed(index)
        #print("Integrator created", index, flush=True)
        platform = mm.Platform.getPlatformByName("Reference")

        #properties = {'CpuThreads': '1'}
        self.simulation = app.Simulation(self.pdb.topology, self.system, self.integrator, platform)#, properties)

        #print("Simulation created created", index, flush=True)
        
        self.simulation.context.setPositions(self.pdb.positions)
        #print("Position set", index, flush=True)

    def __repr__(self):
        pass

    def before_step(self):
        pass

    def after_step(self):
        pass

    def before_sim(self):
        pass

    def after_sim(self):
        pass
    
    def equilibrate(self, temperature, steps):
        '''Initilaizes the simulation objects which where allocated. And
        runs an initial equilibration run to have a set of valid starting
        configuration at T_0.'''
        boltzmann=0.0083144621 #kJ/(mol*K) used always in openMM
        
        self.simulation.context.setVelocitiesToTemperature(temperature*unit.kelvin)
        self.start_sim(temperature, steps)
        
        return boltzmann

    def get_potential_energy(self):
        return self.simulation.context.getState(getEnergy=True).getPotentialEnergy()/unit.kilojoule_per_mole

    def get_data(self):
        '''Extract positions and velocities from lammps.'''
        state = self.simulation.context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)#Here we enforce that all particles are mapped to the 'original' box; may not be needed, can check...
        data = [(state.getPositions(asNumpy=True)/unit.nanometer).flatten(),(state.getVelocities(asNumpy=True)/unit.nanometer).flatten()]
        return data

    def set_data(self, source_sim_data):
        '''Sets the positions and velocities to the new values. Internally OpenMM notices this change and informs the integrator.'''
        self.simulation.context.setPositions(source_sim_data[0].reshape(-1,3)*unit.nanometer)
        self.simulation.context.setVelocities(source_sim_data[1].reshape(-1,3)*unit.nanometer)

    def rescale_velocities(self, rescale_factor):
        velocities = self.simulation.context.getState(getVelocities = True).getVelocities(asNumpy=True)
        self.simulation.context.setVelocities(velocities*rescale_factor)

    def start_sim(self, temperature, steps):
        self.integrator.setTemperature(temperature*unit.kelvin)
        self.simulation.step(steps)

    def finalize(self):
        pass

    def load_config(self, filename):
        pass

