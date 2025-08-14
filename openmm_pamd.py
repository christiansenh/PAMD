from simtk.openmm import app
import simtk.openmm as mm
from simtk import unit
import sys

class OpenMM:
    def __init__(self, index, openmm_parameters=None, platform="Reference", properties={}, system=None):
        #print("Init started", index, flush=True)
        self.index = index
        default_openmm_parameters = {'input_file':'input.pdb', 'force_field':'amber14-all.xml', 'water_model':'amber14/tip3pfb.xml', 'collision_rate':1.0/unit.picosecond, 'timestep':1.0*unit.femtosecond}
        
        if not openmm_parameters:
            openmm_parameters = default_openmm_parameters

        pdb = app.PDBFile(openmm_parameters['input_file'])
        if system==None:
            if 'water_model' in openmm_parameters:
                forcefield = app.ForceField(openmm_parameters['force_field'], openmm_parameters['water_model'])
            else:
                forcefield = app.ForceField(openmm_parameters['force_field'])
            system = forcefield.createSystem(pdb.topology, constraints=None)

        integrator = mm.LangevinIntegrator(500, openmm_parameters['collision_rate'], openmm_parameters['timestep'])

        if platform == "CUDA":
            sim_platform = mm.Platform.getPlatformByName("Reference")
            self.simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
            self.simulation.context.setPositions(pdb.positions)
            self.simulation.integrator.setRandomNumberSeed(index)
        else:
            #print("Integrator created", index, flush=True)
            sim_platform = mm.Platform.getPlatformByName(platform)

            #To avoid terrible performance
            if properties=={} and platform=="CPU":
                properties = {'CpuThreads': '1'}

            self.simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
            self.simulation.context.setPositions(pdb.positions)
            self.simulation.integrator.setRandomNumberSeed(index)
   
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
    
    def equilibrate(self, temperature, steps, gpu_sim_object):
        '''Initilaizes the simulation objects which where allocated. And
        runs an initial equilibration run to have a set of valid starting
        configuration at T_0.'''
        boltzmann=0.0083144621 #kJ/(mol*K) used always in openMM = Avogadro constant N_A * Boltzmann constant k

        self.simulation.context.setVelocitiesToTemperature(float(temperature)*unit.kelvin)
        self.start_sim(float(temperature), steps, gpu_sim_object)
        
        return boltzmann

    def run_steps(self, steps, gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.step(steps)
        else:
            state = self.simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            gpu_sim_object.context.setState(state)
            gpu_sim_object.step(steps)
            state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            self.simulation.context.setState(state)
            
    def set_temperature(self,temperature, gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.integrator.setTemperature(float(temperature)*unit.kelvin)
        else:
            state = self.simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            gpu_sim_object.context.setState(state)
            gpu_sim_object.integrator.setTemperature(float(temperature)*unit.kelvin)
            state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            self.simulation.context.setState(state)      

    def get_potential_energy(self):
        return self.simulation.context.getState(getEnergy=True).getPotentialEnergy()/unit.kilojoule_per_mole

    def get_data(self):
        '''Extract positions and velocities from lammps.'''
        state = self.simulation.context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
        data = [(state.getPositions(asNumpy=True)/unit.nanometer).flatten(),(state.getVelocities(asNumpy=True)/unit.nanometer*unit.picosecond).flatten()]
        return data

    def set_data(self, source_sim_data):
        '''Sets the positions and velocities to the new values. Internally OpenMM notices this change and informs the integrator.'''
        self.simulation.context.setPositions(source_sim_data[0].reshape(-1,3)*unit.nanometer)
        self.simulation.context.setVelocities(source_sim_data[1].reshape(-1,3)*unit.nanometer/unit.picosecond)

    def rescale_velocities(self, rescale_factor):
        velocities = self.simulation.context.getState(getVelocities = True).getVelocities(asNumpy=True)
        self.simulation.context.setVelocities(velocities*rescale_factor)

    def start_sim(self, temperature, steps, gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.integrator.setTemperature(float(temperature)*unit.kelvin)
            self.simulation.step(steps)
        else:
            state = self.simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            gpu_sim_object.context.setState(state)
            gpu_sim_object.integrator.setTemperature(float(temperature)*unit.kelvin)
            gpu_sim_object.step(steps)
            state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            self.simulation.context.setState(state)            
            
    def finalize(self):
        pass

    def load_config(self, filename):
        pass


#Additional state object; greatly optimizes the calculation of e.g. potential energy
class OpenMMGPU(OpenMM):
    def __init__(self, index, openmm_parameters=None, platform="Reference", properties={}, system=None):
        #print("Init started", index, flush=True)
        self.index = index
        default_openmm_parameters = {'input_file':'input.pdb', 'force_field':'amber14-all.xml', 'water_model':'amber14/tip3pfb.xml', 'collision_rate':1.0/unit.picosecond, 'timestep':1.0*unit.femtosecond}
        
        if not openmm_parameters:
            openmm_parameters = default_openmm_parameters

        pdb = app.PDBFile(openmm_parameters['input_file'])
        if system==None:
            if 'water_model' in openmm_parameters:
                forcefield = app.ForceField(openmm_parameters['force_field'], openmm_parameters['water_model'])
            else:
                forcefield = app.ForceField(openmm_parameters['force_field'])
            system = forcefield.createSystem(pdb.topology, constraints=None)

        integrator = mm.LangevinIntegrator(500, openmm_parameters['collision_rate'], openmm_parameters['timestep'])

        if platform == "CUDA":
            sim_platform = mm.Platform.getPlatformByName("Reference")
            self.simulation = app.Simulation(pdb.topology, system, integrator, sim_platform, properties)
            self.simulation.context.setPositions(pdb.positions)
            self.simulation.integrator.setRandomNumberSeed(index)
            self.state = self.simulation.context.getState(getPositions=True, getVelocities=False, getForces=False, getEnergy=False, getParameters=True, getParameterDerivatives=False, enforcePeriodicBox=True, groups=-1)
    
    def equilibrate(self, temperature, steps, gpu_sim_object, minimize_iterations=0):
        '''Initilaizes the simulation objects which where allocated. And
        runs an initial equilibration run to have a set of valid starting
        configuration at T_0.'''
        boltzmann=0.0083144621 #kJ/(mol*K) used always in openMM = Avogadro constant N_A * Boltzmann constant k
        
        gpu_sim_object.context.setState(self.state)
        gpu_sim_object.context.setVelocitiesToTemperature(float(temperature)*unit.kelvin)
        gpu_sim_object.integrator.setTemperature(float(temperature)*unit.kelvin)
        gpu_sim_object.step(steps)
        self.state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True, getParameters=True, getParameterDerivatives=True, enforcePeriodicBox=True, groups=-1)
        self.simulation.context.setState(self.state)
        return boltzmann

    def run_steps(self, steps, gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.step(steps)
        else:
            gpu_sim_object.context.setState(self.state)
            gpu_sim_object.step(steps)
            self.state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True, getParameters=True, getParameterDerivatives=True, enforcePeriodicBox=True, groups=-1)
            self.simulation.context.setState(self.state)

    def set_temperature(self,temperature,gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.integrator.setTemperature(float(temperature)*unit.kelvin)
        else:
            gpu_sim_object.context.setState(self.state)
            gpu_sim_object.integrator.setTemperature(float(temperature)*unit.kelvin)
            self.state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True, getParameters=True, getParameterDerivatives=True, enforcePeriodicBox=True, groups=-1)
            self.simulation.context.setState(self.state)

    def get_potential_energy(self):
        return self.state.getPotentialEnergy()/unit.kilojoule_per_mole

    def get_data(self):
        data = [(self.state.getPositions(asNumpy=True)/unit.nanometer).flatten(),(self.state.getVelocities(asNumpy=True)/unit.nanometer*unit.picosecond).flatten()]
        return data

    def set_data(self, source_sim_data):
        '''Sets the positions and velocities to the new values. Internally OpenMM notices this change and informs the integrator.'''
        self.simulation.context.setPositions(source_sim_data[0].reshape(-1,3)*unit.nanometer)
        self.simulation.context.setVelocities(source_sim_data[1].reshape(-1,3)*unit.nanometer/unit.picosecond)
        self.state = self.simulation.context.getState(getPositions=True, getVelocities=True, getForces=False, getEnergy=False, getParameters=False, getParameterDerivatives=False, enforcePeriodicBox=True, groups=-1)
        
    def rescale_velocities(self, rescale_factor):
        velocities = self.state.getVelocities(asNumpy=True)
        self.simulation.context.setVelocities(velocities*rescale_factor)
        self.state = self.simulation.context.getState(getPositions=True, getVelocities=True, getForces=False, getEnergy=False, getParameters=False, getParameterDerivatives=False, enforcePeriodicBox=True, groups=-1)

    def start_sim(self, temperature, steps, gpu_sim_object):
        if gpu_sim_object == None:
            self.simulation.integrator.setTemperature(float(temperature)*unit.kelvin)
            self.simulation.step(steps)
        else:
            gpu_sim_object.context.setState(self.state)
            gpu_sim_object.integrator.setTemperature(float(temperature)*unit.kelvin)
            gpu_sim_object.step(steps)
            self.state = gpu_sim_object.context.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True, getParameters=True, getParameterDerivatives=True, enforcePeriodicBox=True, groups=-1)
            self.simulation.context.setState(self.state)
            
    def finalize(self):
        pass

    def load_config(self, filename):
        pass
