import numpy as np

class Ising:
    """
    d=2 Ising simulation class

    ...

    Attributes
    ----------
    (no public attributes)

    Methods
    -------
    start_sim(self, temperature, steps, gpu_sim_object):
        performs steps many checkerboard Metropolis updates at given temperature
    """

    def __init__(self, index, L = 64):
        """Initializes two-dimensional Ising model replica"""
        self.index = index
        self.spinConfig = 2 * np.random.randint(2,size=(L,L)) - 1
        self.temp = np.inf
   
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
        '''returns k_B = 1, otherwise does nothing (necessary for compatibility with PAMD framework)'''
        #spin config is already initialized at beta=0, so just return Boltzmann constant (here 1)
        return 1

    def get_potential_energy(self):
        """calculates and returns configurational energy as given by Hamiltonian"""
        return -np.sum(self.spinConfig * (np.roll(self.spinConfig,1,axis=0) + np.roll(self.spinConfig,1,axis=1)))

    def get_magnetization(self):
        """returns magnetization, i.e. sum of all spin variables"""
        return np.sum(self.spinConfig)

    def get_data(self):
        '''Returning spin configuration'''
        return [self.spinConfig.flatten()]

    def get_temperature(self):
        return self.temp

    def set_data(self, source_sim_data):
        '''Sets the spin config received'''
        self.spinConfig = source_sim_data[0].reshape(-1,np.sqrt(len(source_sim_data[0])).astype(int))

    def rescale_velocities(self, rescale_factor):
        '''does nothing (necessary for compatibility with PAMD framework)'''
        # not needed for Ising
        pass

    def start_sim(self, temperature, steps, gpu_sim_object):
        """performs steps many checkerboard Metropolis updates at given temperature
        Parameters
        ----------
        temperature : float (double-precision)
            temperature at which simulation is performed
        steps : int
            number of MCS sweeps
        gpu_sim_object : None
            included for compatibility reasons 
        """
        self.temp = temperature
        beta = 1. / temperature
        L = len(self.spinConfig)
        sitesA = np.array([ [(x + y) % 2 == 0 for x in range(L)] for y in range(L)])
        sitesB = np.array([ [(x + y) % 2 == 1 for x in range(L)] for y in range(L)])
    
        for _ in range(steps):
            #sublattice A (black checkerboard squares)
            # dE = 2 * self.spinConfig[sitesA] * (np.roll(self.spinConfig,1,axis=0)[sitesA] + np.roll(self.spinConfig,1,axis=1)[sitesA] + np.roll(self.spinConfig,-1,axis=0)[sitesA] + np.roll(self.spinConfig,-1,axis=1)[sitesA]) # you would think this is faster but it isn't => probably speed up can be achieved by storing the sublattices separately
            dE = (2 * self.spinConfig * (np.roll(self.spinConfig,1,axis=0) + np.roll(self.spinConfig,1,axis=1) + np.roll(self.spinConfig,-1,axis=0) + np.roll(self.spinConfig,-1,axis=1))) [sitesA]

            flip = np.exp(-beta*dE) > np.random.random(size=L*L//2)
            self.spinConfig[sitesA] = self.spinConfig[sitesA] * (1 - 2*flip)

            #sublattice B (white checkerboard squares)
            # dE = 2 * self.spinConfig[sitesB] * (np.roll(self.spinConfig,1,axis=0)[sitesB] + np.roll(self.spinConfig,1,axis=1)[sitesB] + np.roll(self.spinConfig,-1,axis=0)[sitesB] + np.roll(self.spinConfig,-1,axis=1)[sitesB])
            dE = (2 * self.spinConfig * (np.roll(self.spinConfig,1,axis=0) + np.roll(self.spinConfig,1,axis=1) + np.roll(self.spinConfig,-1,axis=0) + np.roll(self.spinConfig,-1,axis=1))) [sitesB]

            flip = np.exp(-beta*dE) > np.random.random(size=L*L//2)
            self.spinConfig[sitesB] = self.spinConfig[sitesB] * (1 - 2*flip)     
            
    def finalize(self):
        '''does nothing (necessary for compatibility with PAMD framework)'''
        pass