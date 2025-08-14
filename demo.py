#this is the demo class
import numpy as np

class Demo:
    def __init__(self,index):
        self.rank=index
        self.i=np.array([index])
        self.positions = np.array([index+0.1,index+0.2,index+0.3])
        self.velocities = np.array([index+0.4,index+0.5,index+0.6])

    def __repr__(self):
        return 'Sim_{}'.format(self.i)

    def _update(self,index,positions,velocities):
        self.i=index
        self.positions=positions
        self.velocities=velocities

    def before_sim(self):
        return 1

    def equilibrate(self, temperature, steps,gpu_sim_object=None):
        '''Equilibrate the simulations at (typically) high temperature. This function
        needs to return the boltzmann constant in the units used by the simulation'''
        return 1

    def get_potential_energy(self):
        return -np.sum(self.positions)

    def get_data(self):
        '''Redistribute replicas on process level. Without any communication via MPI.'''
        return [self.i,self.positions,self.velocities]

    def set_data(self,source_sim_data):
        '''Set the "dest_sim_object" to the state of the data fed in from the
        "source_sim_data".'''
        self._update(*source_sim_data)

    def rescale_velocities(self,rescale_factor):
        pass

    def start_sim(self,temperature,steps,gpu_sim_object=None):
        pass
    
    def finalize(self):
        pass

    def load_config(self, filename):
        pass


    def before_step(self):
        data=self.get_data()
        assert np.all(data[0]==np.array(data[1],dtype=int)) and np.all(data[0]==np.array(data[2],dtype=int)), "Mismatch of family index and corresponing data."


    def after_step(self):
        data=self.get_data()
        assert np.all(data[0]==np.array(data[1],dtype=int)) and np.all(data[0]==np.array(data[2],dtype=int)), "Mismatch of family index and corresponing data."
        
    def after_sim(self):
        return 1
