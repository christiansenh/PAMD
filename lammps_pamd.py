#here the functions for lammps are defined
from lammps import lammps
from mpi4py import MPI
import numpy as np
import ctypes
import sys

class Lammps:
    def __init__(self, index, lammps_parameters=None, comm=MPI.COMM_WORLD):
        '''Allocates and initializes the lammps objects'''
        self.lammps_parameters = {'timestep':2, 'initial_temperature_seed':42, 'thermostat_seed':101010, 'damping_time':10, 'config_file':'example_LJ.in'}
        print(self.lammps_parameters)
        if lammps_parameters:
            self.lammps_parameters = lammps_parameters
        print(self.lammps_parameters)
        self.lmp = lammps(comm=comm.Split(index))#,cmdargs=["-screen","none"]) #to enable lammps output on console
        self.lmp.file(self.lammps_parameters['config_file'])
        self.lmp.command("thermo_modify norm no")#because default for units lj is to normalize, we disable normalize always...
        self.lammps_parameters["initial_temperature_seed"] += index
        self.lammps_parameters["thermostat_seed"] += index

        self.lmp.command('thermo_style multi')

    def __repr__(self):
        pass

    def before_sim(self):
        return 1

    def before_step(self):
        return 1

    def equilibrate(self, temperature, steps, gpu_sim_object=None):
        '''Initilaizes the simulation objects which where allocated. And
        runs an initial equilibration run to have a set of valid starting
        configuration at T_0.'''
        self.lmp.command("velocity all create {:f}".format(temperature)+" {initial_temperature_seed:d} rot yes dist gaussian".format(**self.lammps_parameters))
        self.lmp.command("fix PAMD_1 all langevin {:f} {:f}".format(temperature,temperature)+" {damping_time:f} {thermostat_seed:d}".format(**self.lammps_parameters))

        self.lmp.command('run {}'.format(steps))
        boltzmann=self.lmp.extract_global('boltz')#,1) #with units real should be 0.0019872041(18) kcal/(mol*K)
        return boltzmann        

    def get_potential_energy(self):
        self.lmp.command('run 0')
        return self.lmp.extract_compute('thermo_pe',0,0)

    def _get_positions(self):
        '''Extract positions from lammps'''
        x = self.lmp.gather_atoms('x',1,3)
        x = np.ctypeslib.as_array(x)
        x = np.frombuffer(x,dtype=x.dtype.name)
        return x

    def _get_image_flags(self):
        im_flags = self.lmp.gather_atoms("image",0,1)
        im_flags = np.ctypeslib.as_array(im_flags)
        im_flags = np.frombuffer(im_flags,dtype=im_flags.dtype.name)
        return im_flags
        
    def _get_velocities(simulation_object):
        '''Extract velocities from lammps.'''
        v = self.lmp.gather_atoms('v',1,3)
        v=np.ctypeslib.as_array(v)
        v=np.frombuffer(v,dtype=v.dtype.name)
        return v

    def get_data(self):
        '''Extract positions and velocities from lammps.'''
        data = [self._get_positions(), self._get_image_flags(), self._get_velocities()]
        return data

    def set_data(self, source_sim_data):
        '''Set the "dest_sim_object" to the state of the data fed in from the
        "source_sim_data".'''
        self.lmp.scatter_atoms('x',1,3,source_sim_data[0].ctypes.data)
        self.lmp.scatter_atoms('image',0,1,source_sim_data[1].ctypes.data)
        self.lmp.scatter_atoms('v',1,3,source_sim_data[2].ctypes.data)

    def rescale_velocities(self, rescale_factor):
        '''Has to be reimplemented for arrays'''
        v=get_velocities_pointer(self.lmp)[0]
        v*=rescale_factor

    def start_sim(self, temperature, steps):
        self.lmp.command("unfix PAMD_1")
        self.lmp.command("fix PAMD_1 all langevin {:f} {:f}".format(temperature,temperature)+" {damping_time:f} {thermostat_seed:d}".format(**lammps_parameters))
        self.lmp.command('run {}'.format(steps))

    def after_sim(self):
        return 1

    def finalize(self):
        self.lmp.close()

    def load_config(self, filename):
        pass
