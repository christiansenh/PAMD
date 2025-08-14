import numpy as np
import sys
from mpi4py import MPI
from scipy.optimize import brentq

"""DEBUG flags:
* 0: reset family indices at each temperature (can be used to reconstruct full family tree)
* 1: (not currently in use)
* 2: compares the energy histogram after the resampling step with what it should look like (assertion test)
* 3: debug logging for testing communication overhead
* 4: **very** verbous send/receive information
* 5: output Benchmark quantities rho_t,rho_s,f, and R_eff(E) to stdin at each T
"""

DEBUG = [1, 2, 5]

# test that checks whether real indices result in a consistent family distribution
DEBUG_SEND_FAMILY = True

class Benchmark:
    """collection of functions that benchmark / monitor general PA performance"""

    IGNORE_RHO_T_10PERCENT_WARNING = False
    IGNORE_ONLY_ONE_FAMILY_WARNING = False

    IGNORE_EFF_POP_SIZE_10PERCENT_WARNING = False


    def calc_family_quantities(family_indices, disable_warnings=False):
        """ calculates PA family quantities rho_t, rho_s and f by Wang et al. (http://dx.doi.org/10.1103/PhysRevE.92.063307) """
        populationSize = len(family_indices)

        # find surviving families and number of descendants (Note: N_i corresponds to n_i scaled by the population size)
        survivingFamilies, Ni = np.unique(family_indices, return_counts=True)

        # see Eq. (28)
        rhoT = np.sum(Ni**2)/populationSize
        
        # see Eq. (30) and (31) for rho_s
        rhoS = np.exp(1./populationSize*np.sum(Ni*np.log(Ni)))

        # number of surviving families
        f = len(survivingFamilies)

        if not(disable_warnings):
            if not(Benchmark.IGNORE_RHO_T_10PERCENT_WARNING) and rhoT * 10 > populationSize:
                Benchmark.IGNORE_RHO_T_10PERCENT_WARNING = True
                print("[Warning] rho_t exceeds R/10. Consider increasing the population size or equilibration time at each temperature.", file=sys.stderr)
            
            if not(Benchmark.IGNORE_ONLY_ONE_FAMILY_WARNING) and f == 1:
                Benchmark.IGNORE_ONLY_ONE_FAMILY_WARNING = True
                print("[Warning] Only one remaining family, i.e. all replicas have a common ancestor. This indicates equilibration has failed.", file=sys.stderr)

        return rhoT,rhoS,f,populationSize
        
    def calc_eff_pop_size(seq,BIN_SIZE=None,disable_warnings=False):
        """
        returns effective population size for a given observable as defined by Weigel et al. (https://doi.org/10.1103/PhysRevE.103.053301) in Eq. (21)
        params:
        Oi: measurement sequence in replica space (e.g. energies of all replicas at the current temperature)
        BIN_SIZE (optional): bin size used for estimate (should be well above tau_int) -- if BIN_SIZE is not set, BIN_SIZE is set self-consistently such that BIN_SIZE approx. 10 * R / R_eff
        returns:
        effective population size (Note, that due to statistical fluctuation the estimate for R_eff can be larger than R)
        """

        # automatic BIN_SIZE selection
        if BIN_SIZE == None:
            bin_size = 10
            # do at most 20 iterations (in practise will be much less)
            for i in range(20):
                if i == 19:
                    print("[Error] Bin_size did not converge during the calculation of the effective population size.", file=sys.stderr)
                new_bin_size = int(np.round(10 * len(seq) / Benchmark.calc_eff_pop_size(seq,bin_size)))
                # make sure we have at least 5 bins
                if 5 * new_bin_size > len(seq):
                    bin_size = len(seq) // 5
                    return Benchmark.calc_eff_pop_size(seq,bin_size,disable_warnings)
                # once bin size goes down for the first time assume convergence
                if new_bin_size <= bin_size:
                    bin_size = int(np.round(new_bin_size + (bin_size - new_bin_size) / 2))
                    return Benchmark.calc_eff_pop_size(seq,bin_size,disable_warnings)
                


                bin_size = new_bin_size

        # calculate number of bins from given bin size
        NUM_BINS = (len(seq) // BIN_SIZE)
        
        # truncate input to multiple of block size
        Oi = seq[:NUM_BINS * BIN_SIZE]
        SAMPLE_SIZE = NUM_BINS * BIN_SIZE
        
        #calculate block averages
        sumAll = np.sum(Oi)
        # meansBins = np.array([np.mean(Oi[i*BIN_SIZE:(i+1)*BIN_SIZE]) for i in range(NUM_BINS)])
        meansBins = np.mean(np.reshape(Oi,(NUM_BINS,-1)),axis = 1)
        meanAll = sumAll / NUM_BINS / BIN_SIZE
        
        #naiive variance over sample
        sigma2 = np.sum((Oi-meanAll)**2) / (SAMPLE_SIZE - 1)

        #estimated variance of the mean taking into account correlation
        sigmaBar2 = np.mean((meansBins - meanAll)**2)/(NUM_BINS - 1)

        # explanation of the (NUM_BINS - 2) / NUM_BINS correction:
        # - meansBins: approximately normal distributed (As bin size goes to inf they approach a normal distribution)
        # - following Cochran's theorem the sum of iid Y_i^2 with Y_i ~ N(0,1) is chi-square distributed with k = NUM_BINS
        # - hence, the estimator 1 / sigmaBar is inverse chi-square distributed which has expectation 1/(k-2)
        # - taking into account correct scaling this shows that the estimator sigmaBar2 is biased by a factor k / (k-2)
        #   and therefore is unbiased as k->inf
        # - for finite number of bins bias is corrected by multiplying with (NUM_BINS - 2) / NUM_BINS
        R_eff = sigma2 / sigmaBar2 * (NUM_BINS - 2) / NUM_BINS

        # since we cut off some of the original sequence, correct R_eff by a factor of len(seq) / SAMPLE_SIZE
        R_eff *= len(seq) / SAMPLE_SIZE

        if not(Benchmark.IGNORE_EFF_POP_SIZE_10PERCENT_WARNING) and R_eff * 10 < len(seq):
            Benchmark.IGNORE_EFF_POP_SIZE_10PERCENT_WARNING = True
            print("[Warning] The effective population size is less than 10% of the actual population size. Consider increasing the population size or equilibration time at each temperature.", file=sys.stderr)

        return R_eff

class Resampler:
    """Resampling class"""
    MULTINOMIAL = 0
    SYSTEMATIC = 1
    def __init__(self,algorithm=MULTINOMIAL):
        self._alg = algorithm
    def systematic(self, n, w):
        """ Runs systematic resampling (https://doi.org/10.1080/10618600.1996.10474692) on a population of n replicas with weights w
        Params
        ------------
        n: number of replicas
        w: weights (this should be a numpy array of length n that is normalized to one)
        """
        u0 = np.random.random()
        assert(np.abs(np.sum(w)-1) < 1e-13)
        cw = np.concatenate(([0],np.cumsum(w) * n))
        ret = np.ceil(cw[1:] - u0) - np.floor(cw[:-1] - u0) - 1
        ret[ret < 0] = 0
        ret += 1e-10 # making sure a.99999999999 is a+1 and not a
        ret = ret.astype(int)
        assert(np.sum(ret)==n)
        return ret

    def multinomial(self, *args, **kwargs):
        """see np.random.multinomial"""
        return np.random.multinomial(*args, **kwargs)
    
    def set_default_method(self,algorithm=MULTINOMIAL):
        """changes default resampling method"""
        self._alg = algorithm

    def resample(self,n,w):
        """resamples using the set resampling method"""
        if self._alg == self.MULTINOMIAL:
            return self.multinomial(n,w)
        if self._alg == self.SYSTEMATIC:
            return self.systematic(n,w)
        raise Exception(f"Unknown resampling algorithm {self._alg}")

ResamplerObj = Resampler(Resampler.SYSTEMATIC)

class Simulation:
    '''Main Class for the simulation with population annealing.'''
    def __init__(self, replicas_per_process, seed_offset=0, comm=MPI.COMM_WORLD, gpu_sim_object=None, adaptiveNumUpdates = True):
        self.replicas_per_process = replicas_per_process
        self.comm = comm
        self.gpu_sim_object = gpu_sim_object
        
        self.replica = self.comm.allreduce(self.replicas_per_process)
        self.overlap = 0.5
        self.equilibration_steps = 10
        self.simulation_steps_per_temp = 10
        self.start_temp = 450 #suitable for realistic FF-parameters but strongly system dependent
        self.end_temp = 180   #suitable for realistic FF-parameters but strongly system dependent

        self.sim_temp = self.start_temp

        self.simulations = None
        self.boltzmann = None

        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        self.adaptiveNumUpdates = adaptiveNumUpdates
        self.minEffPopSize = 0
        if self.adaptiveNumUpdates:
            self.minEffPopSize = 0.75
        self.simulation_steps_at_last_temp = 0
        # number of updates is capped at 1,000 times the number of updates set
        self.maxAdaptiveNumUpdates = 1_000

        #if DEBUG:
        #    self.debug_file = open('debug_{}.log'.format(self.rank), 'w')
        #self.outfile = open('outi_'+str(self.rank), 'w')

        self.set_threads_per_compute_unit(1)

        np.random.seed(self.rank+seed_offset)
        self.family_indices = np.array([self.get_global_process_from_local_process(i) for i in range(self.replicas_per_process)])
        
        # To calculate the eff. population size the resampled replica have to be placed adjacent to one another (called 'real' indexing)
        # Multi-node PA requires load balancing which distributes replicas within nodes (called 'memory' indexing) breaking the adjacency condition
        # As a compromise, replicas are stored following the memory indices and `real2mem_indices` and `mem2real_indices` allow to translate between the two
        self.real_indices = np.array([self.get_global_process_from_local_process(i) for i in range(self.replicas_per_process)])
        


    def set_threads_per_compute_unit(self, threads_per_compute_units):
        """set threads per compute unit, i.e. node
        
        PAMD uses this setting to attempt to keep communication local to compute units
        
        Params
        ------------
        threads_per_compute_units: number of threads on node, e.g. cores per machine, threads per gpu, ...
        
        Returns
        ------------
        None
        """
        self.threads_per_compute_units = threads_per_compute_units #e.g. cores per machine, threads per gpu, ...
        master_group = self.comm.group.Incl(range(0, self.size, self.threads_per_compute_units))
        self.master_comm = self.comm.Create_group(master_group)
        self.machine_comm = self.comm.Split(self.rank // self.threads_per_compute_units)
                
    def get_global_process_from_local_process(self, local_process):
        """converts local replica id to global one
        Params
        ------------
        local_process: id of local replica
        Returns
        ------------
        global replica id
        """
        return self.rank * self.replicas_per_process + local_process

    def get_rank_from_global_process(self, global_process):
        """returns id of thread that owns replica with global id global_process
        Params
        ------------
        global_process: global replica id
        Returns
        ------------
        returns thread id of thread that owns replica
        """
        return global_process // self.replicas_per_process

    def get_local_process_from_global_process(self, current_process):
        """converts global replica id to local one
        Params
        ------------
        current_process: id of global replica
        Returns
        ------------
        local replica id
        """        
        return current_process % self.replicas_per_process

    def calc_overlap(self, trial_temp, current_temp, all_pot_energies):
        '''Calculates the overlap of the potential energy histograms. The
        energies are normalized for numerical stability.
        Params
        ------------
        trial_temp: proposed new temperature
        current_temp: current temperature
        all_pot_energies: array containing the pot. energies of the population at T = current_temp
        Returns
        ------------
        estimated overlap of histogram at current_temp and the histogram at trial_temp'''
        if trial_temp == 0:
            return 0
        beta_step = (1. / trial_temp - 1. /  current_temp) / self.boltzmann
        this_pot_energies = all_pot_energies-np.min(all_pot_energies) #may also chose other (faster?) functions than np.min, e.g. just all_pot_energies[0]
        Q = np.mean(np.exp(-beta_step*this_pot_energies))
        #if 1 in DEBUG:
        #    self.debug_file.write('T1={}, T2={},\nall_pot_energies:{}\nthis potential energies {}\nQ {}\n'.format(trial_temp, current_temp, all_pot_energies, this_pot_energies, Q))
        return np.mean(np.minimum(np.exp(-beta_step*this_pot_energies)/Q, 1))

    def root_overlap(self, trial_temp, current_temp, all_pot_energies):
        '''Finds the temperature at which the overlap equals the target overlap
        of the constant overlap PAMD simulation.
        Params
        ------------
        trial_temp: proposed new temperature
        current_temp: current temperature
        all_pot_energies: array containing the pot. energies of the population at T = current_temp
        Returns
        ------------
        difference between the estimated overlap of histogram at current_temp and the histogram at trial_temp and the desired overlap
        '''
        return self.calc_overlap(trial_temp, current_temp, all_pot_energies) - self.overlap

    def redistribute_locally(self, sends):
        '''Redistribute replicas on process level. Without any communication via MPI.
        Params
        -------
        sends - array of replica indices, first entry is source, remaining indices are destinations'''
        source_data = self.simulations[sends[0]].get_data()
        for rec in sends[1:]:
            self.simulations[rec].set_data(source_data)

    def transfer_locally(self, lower_number_of_remaining_replicas):
        '''Replaces locally to be culled replicas with to be copied replicas and returns a) positions of replicas that are empty and b) positions of replicas to be copied which could not be balanced locally
        Params
        --------
        lower_number_of_remaining_replicas - array containing the number of copies to be made of each local replica. Number of copies is equal to r_i - 1, so a number of -1 copies corresponds to r_i=0, i.e. culling.
        
        Returns
        --------
        tuple of two np.arrays a,b with
        a) positions of replicas that are empty and 
        b) positions of replicas to be copied which could not be balanced locally*
        * The input array lower_number_of_remaining_replicas is updated during the execution and then contains the number of copies that need global communication.'''
        
        #The replicas which are replicated the most are chosen lastly to
        #be redistributed locally. So to keep them for the transfer
        #to other machines in order which reduces communication overhead
        len_lower_number_of_remaining_replicas = len(lower_number_of_remaining_replicas)
        index_order = np.argsort(lower_number_of_remaining_replicas)
        ordered = lower_number_of_remaining_replicas[index_order]

        if ordered[0] * ordered[-1] > 0: #check if either all replicas are culled or all replicas will have at least two decedents
            if ordered[0] < 0: # all local replica culled (nothing to be distributed locally)
                return (index_order, np.array([], dtype=int))
            # else every replica will have at least two decedents (no free space to distribute locally)
            return (np.array([], dtype=int), index_order)
        
        #no replica culled (ordered[0] == 0) or no replica with more than one descendent (ordered[-1] == 0)
        if ordered[0] * ordered[-1] == 0:
            culledIndices = None
            toBeCopiedIndices = None
            if ordered[0] == 0:
                # no replica culled
                culledIndices = np.array([], dtype=int)
            else:
                # last replica in order to be culled
                last_acc = np.arange(len_lower_number_of_remaining_replicas)[(ordered < 0)][-1]
                culledIndices = index_order[:last_acc+1]
            
            if ordered[-1] == 0:
                # no replica has more than one descendent
                toBeCopiedIndices = np.array([], dtype=int)
            else:
                #first replica in order not to be culled
                first_don = np.arange(len_lower_number_of_remaining_replicas)[ordered > 0][0]
                toBeCopiedIndices = index_order[first_don:]
            
            return culledIndices, toBeCopiedIndices

        # At this point the function will have terminated unless ordered[0] * ordered[-1] < 0, which means there exists at least one replica that is culled and at least one replica which has to be copied. Thus, the culled positions can be filled with to be made copies locally w/o MPI.

        # "Inverse" of index_order, i.e. (lower_number_of_remaining_replicas[index_order][reverse_indices]==lower_number_of_remaining_replicas).all() is True
        reverse_indices = np.argsort(index_order)
        # Change stored family and real indices to index order
        self.family_indices[:] = self.family_indices[index_order]
        self.real_indices[:] = self.real_indices[index_order]

        # index of last "acceptor" (last replica to be culled)
        last_acc = np.arange(len_lower_number_of_remaining_replicas)[(ordered < 0)][-1]
        # index of first "donor" (first replica with more than one descendent)
        first_don = np.arange(len_lower_number_of_remaining_replicas)[ordered > 0][0]
        # counting variable of next culled replica to be filled
        fill_index = 0
        #loop through donors starting with the smaller number of copies to be made
        for j in range(first_don, len_lower_number_of_remaining_replicas):
            sends = [index_order[j]]
            #while there are more copies to be made
            while ordered[j] > 0:
                ordered[fill_index] += 1
                self.real_indices[fill_index] = self.real_indices[j] + ordered[j]
                ordered[j] -= 1
                self.family_indices[fill_index] = self.family_indices[j]
                sends.append(index_order[fill_index])
                fill_index += 1
                if fill_index > last_acc:
                    #break if there are no more acceptors
                    break
            else:
                self.redistribute_locally(sends)
                continue
            self.redistribute_locally(sends)
            #break if no more acceptors
            break

        #if last donor is no longer a donor, go to next
        if ordered[j] == 0:
            j += 1

        #list of acceptors (remaining culled replicas)
        needed_indices = np.array(index_order[fill_index:last_acc+1])
        #list of remaining donors (remaining replicas with more than one copy )
        remaining_indices = index_order[j:]
        #revert indexing of families and real indices
        self.family_indices[:] = self.family_indices[reverse_indices]
        self.real_indices[:] = self.real_indices[reverse_indices]
        #update number of copies
        lower_number_of_remaining_replicas[:] = ordered[reverse_indices]
        return needed_indices, remaining_indices

    def transfer(self, lower_number_of_remaining_replicas,ordering=('des','asc')):
        '''Determines the transferred replicas on the next-lower
            level and returns the respective indices and amounts.
            Params
            --------
            lower_number_of_remaining_replicas - array containing the number of copies to be made of each replica group. Negative values correspond to number of copies to be received
            ordering - tuple containing in which order acceptors (first entry) and donors (second entry) are processed (default=('des','asc')). Supported orders are des, asc, and rnd for descending, ascending, and random processing order.
            Returns
            --------
            tuple of two np.arrays a,b that each have one entry per group with each entry containing
            a) an array containing destination indices and respective number of copies to be sent (array is empty for non-donors)
            b) an array containing from which groups copies are received from (array is empty for non-acceptors)
            '''
        len_lower_number_of_remaining_replicas = len(lower_number_of_remaining_replicas)
        send_indices = [[] for i in range(len_lower_number_of_remaining_replicas)]
        receive_indices = [[] for i in range(len_lower_number_of_remaining_replicas)]
        index_order = np.argsort(lower_number_of_remaining_replicas)
        ordered = lower_number_of_remaining_replicas[index_order]
        #if no replica can be moved return empty send and receive lists
        if ordered[0] * ordered[-1] >= 0:
            return (send_indices, receive_indices)
        last_acc = np.arange(len_lower_number_of_remaining_replicas)[ordered < 0][-1]+1
        first_don = np.arange(len_lower_number_of_remaining_replicas)[ordered > 0][0]

        #change order of acceptors according to ordering[0]
        if ordering[0]!='asc':
            if ordering[0]=='des':
                low_order = np.arange(last_acc-1,-1,-1) 
            elif ordering[0]=='rnd':
                low_order = np.random.permutation(np.arange(last_acc,dtype=int))
            else:
                raise NotImplementedError ("Only ascending, descending and random ordering of the replicas have been implemented so far.")
            ordered[:last_acc] = ordered[:last_acc][low_order]
            index_order[:last_acc] = index_order[:last_acc][low_order]

        #change order of donors according to ordering[1]
        if ordering[1]!='asc':
            if ordering[1]=='des':
                high_order = np.arange(len_lower_number_of_remaining_replicas-first_don-1,-1,-1) # should be the same really
            elif ordering[1]=='rnd':
                high_order = np.random.permutation(np.arange(len_lower_number_of_remaining_replicas-first_don,dtype=int))
            else:
                raise NotImplementedError ("Only ascending, descending and random ordering of the replicas have been implemented so far.")
            ordered[first_don:] = ordered[first_don:][high_order]
            index_order[first_don:] = index_order[first_don:][high_order]

        # "Inverse" of index_order, i.e. (lower_number_of_remaining_replicas[index_order][reverse_indices]==lower_number_of_remaining_replicas).all() is True
        reverse_indices = np.argsort(index_order)
        fill_index = 0

        #loop through donors
        for j in range(first_don, len_lower_number_of_remaining_replicas):
            while ordered[j] > 0:
                transfer = min(-ordered[fill_index], ordered[j])
                #replica ordered[j] is transferred "transfer" many times to replica ordered[fill_index]
                ordered[fill_index] += transfer
                ordered[j] -= transfer
                send_indices[index_order[j]].append([index_order[fill_index], transfer])
                receive_indices[index_order[fill_index]].append(index_order[j])
                if ordered[fill_index] == 0:
                    #If acceptor no longer is accepting, go to next acceptor
                    fill_index += 1
                if fill_index == last_acc:
                    #break if there are no more acceptors
                    break
            else:
                continue
            #break if there are no more acceptors
            break

        lower_number_of_remaining_replicas[:] = ordered[reverse_indices]
        return (send_indices, receive_indices)

    class SendObject():
        def __init__(self, send_info):
            self.target_rank = send_info[0]
            self.number_of_sent_replicas = send_info[1]
            self.container = []
            self.transfer_info = []
            self.requests = None
        def prepare_send_data(self, remaining_replica_indices, remaining_replica_counts, family_indices, real_indices , simulations, communicator):
            number_of_datasets = len(simulations[0].get_data())
            total = 0 #number of sent replicas
            if 4 in DEBUG:
                print("self.target_rank: ", self.target_rank,"\n",
                "self.number_of_sent_replicas: ", self.number_of_sent_replicas,"\n",
                "remaining_replica_indices: ",remaining_replica_indices,"\n",
                "remaining_replica_counts: ",remaining_replica_counts,"\n",
                "family_indices: ",family_indices,"\n",
                "real_indices: ",real_indices)
            index_counter = np.arange(len(remaining_replica_counts))[remaining_replica_counts > 0][0]
            while total < self.number_of_sent_replicas: #
                transfer = min(remaining_replica_counts[index_counter], self.number_of_sent_replicas - total)
                remaining_replica_counts[index_counter] -= transfer
                total += transfer
                self.transfer_info.append([transfer, family_indices[remaining_replica_indices[index_counter]],
                real_indices[remaining_replica_indices[index_counter]]+1+remaining_replica_counts[index_counter]])
                if 4 in DEBUG:
                    print(self.transfer_info[-1])
                self.container.append(simulations[remaining_replica_indices[index_counter]].get_data())
                if remaining_replica_counts[index_counter] == 0:
                    index_counter += 1
            communicator.send(self.transfer_info, dest=self.target_rank, tag=0)

            self.requests = []
            for send_i, cont in enumerate(self.container):
                for j, elem in enumerate(cont):
                    tag = 1+send_i*number_of_datasets+j
                    self.requests.append(communicator.Isend(elem, dest=self.target_rank, tag=tag))

    class ReceiveObject():
        def __init__(self, rec_info, needed_replica_indices, simulations):
            self.degeneracy = rec_info[0]
            self.replica_indices = needed_replica_indices[:self.degeneracy]
            self.family_index = rec_info[1]
            self.lowestRealIndex = rec_info[2]
            self.requests = []
            data_info = [((len(entry), np.array(entry).dtype.name)) for entry in simulations[0].get_data()]
            self.container = [np.empty(info[0], dtype=info[1]) for info in data_info]
        def create_requests(self, single_send_index, receives, communicator):
            for i, cont in enumerate(self.container):
                tag = 1+single_send_index*len(self.container)+i
                self.requests.append(communicator.Irecv(cont, source=receives, tag=tag))
        def update_dest_sim_object(self, family_indices, real_indices, simulations):
            for i, val in enumerate(self.requests):
                if val.Test():
                    del self.requests[i]
            if len(self.requests) == 0:
                for index_counter,index in enumerate(self.replica_indices):
                    family_indices[index] = self.family_index
                    real_indices[index] = self.lowestRealIndex + index_counter
                    simulations[index].set_data(self.container)
                return True
            return False

    def prepare_send_information(self, receives, communicator):
        '''Prepare receivement of data.'''
        rec = []
        for receive in receives:
            rec.append(communicator.recv(source=receive, tag=0))
        return rec

    def _setup_run(self, simulations):
        self.simulations = simulations

        #Assert that correct number of total replicas is chosen, that is
        #The simulation run was started with the correct number starting configurations
        #!!!Need to be changed when we allow starts with less "starting" configuration
        #assert self.replicas_per_process == len(simulations), "The length of the simulation vector does not match the number of replicas"
        #Total number of replicas has to be divisible without remainder by size of communicator
        assert self.replica % self.size == 0, "Number of replicas must be dividable by number of processors!"
        #Total number of replicas has to be divisible without remainder by local number of replicas
        #assert self.replica % self.replicas_per_process == 0, "Number of replicas has to be integer divisible by number or processes per machine!"
        #End temperature must be smaller or equal to start_temp
        assert self.end_temp <= self.start_temp, "End temperature must be smaller or equal to start_temp!"
        
        self.comm.Barrier() #!!!Needed?
        

    def equilibrate(self):
        """Initialize simulations at the highest temperature"""
        for simulation in self.simulations:
            self.boltzmann = simulation.equilibrate(self.start_temp, self.equilibration_steps, self.gpu_sim_object)

    def simulation_step(self, temp):
        """
        runs one PA step consisting of 
        1) finding the next temperature satisfying the given overlap criterion
        2) reweight and resample the population from temp to the temperature found in 1) and rescale velocities to new temperature
        3) perform decorrelating updates (MD or MC)
        Params
        --------
        temp: OLD temperature from which to resample from to the NEW temperature
        Returns
        --------
        NEW temperature
        """

        # 1) finding the next temperature satisfying the given overlap criterion
        next_temp = temp

        # Calculate all pot. energies and pass them to the master thread
        try:
            DEBUG_SEND_FAMILY
        except NameError:
            DEBUG_SEND_FAMILY = False
        sendbuf = np.empty((self.replicas_per_process,3))
        for index, sim in enumerate(self.simulations):
            sendbuf[index,0] = sim.get_potential_energy()
            sendbuf[index,1] = self.real_indices[index]
            sendbuf[index,2] = self.family_indices[index]
        self.comm.Barrier()
        if self.rank == 0:
            recvbuf = np.empty((self.replica,3))
        else:        
            recvbuf = None
        
        # get physical indices and generate real2mem_indices
        self.comm.Gather(sendbuf=sendbuf, recvbuf=(recvbuf, self.replicas_per_process*3), root=0)
        
        # Master thread finds next temperature such that histogram overlap criterion is satisfied
        if self.rank == 0:
            all_pot_energies = recvbuf[:,0]
            all_mem2real_indices = recvbuf[:,1].astype(int)
            all_family_indices = recvbuf[:,2].astype(int)
            all_real2mem_indices = np.empty((self.replica),dtype=int)

            #all_real2mem_indices = np.argsort(all_mem2real_indices) should do the same once all_mem2real_indices is correct
            for i in range(self.replica):
                all_real2mem_indices[all_mem2real_indices[i]] = i
            
            # assert that every index should occur only once
            assert(len(all_mem2real_indices) == len(np.unique(all_mem2real_indices)))
            assert(np.all(all_mem2real_indices >= 0))

            if DEBUG_SEND_FAMILY:
                #check that families are adjacent in real index space
                # print(all_family_indices[all_real2mem_indices])
                assert(np.all(all_family_indices[all_real2mem_indices][:-1] <= all_family_indices[all_real2mem_indices][1:]))

            # calculate all quantities even without DEBUG option to enable poor equilibration warnings by default
            rho_t,rho_s,f,R = Benchmark.calc_family_quantities(all_family_indices)
            Reff = Benchmark.calc_eff_pop_size(all_pot_energies[all_real2mem_indices], disable_warnings=not(self.adaptiveNumUpdates))
            if 5 in DEBUG:
                print(temp,rho_t,rho_s,f,R,Reff,self.simulation_steps_at_last_temp)

            delta_temp = 0.05*temp
            while True: #Due to numerical problems, do not choose temperature range too big; first determine appropriate range
                next_temp -= delta_temp
                if self.root_overlap(next_temp, temp, all_pot_energies) < 0:
                    next_temp = brentq(self.root_overlap, next_temp, next_temp+delta_temp, xtol=0.0005*temp, args=(temp, all_pot_energies))#brentq is a root finding algorithm combining newton and bisection
                    if next_temp <= self.end_temp:
                        next_temp = self.end_temp
                    break
                if next_temp <= self.end_temp:
                    next_temp = self.end_temp
                    break

            # deltaBeta = 1/(kT_new) - 1/(kT_old)
            beta_step = (1./next_temp-1./temp)/self.boltzmann

            #scaling to prevent numerical instabilities (due to normalization weights are not affected by offset)
            this_pot_energies = all_pot_energies-np.min(all_pot_energies)
            
            # Boltzmann weights ( ~ exp(-beta_step * E)) are calculated and normalized and passed to the Resampler object which draws self.replica ( = population size) many samples from the weight distribution. Number of copies is reshaped to a two-dimensional array of dimensions (number of computing nodes) times (number of replicas in each node)
            total_new_number_replicas = ResamplerObj.resample(self.replica, np.exp(-beta_step*this_pot_energies)/np.sum(np.exp(-beta_step*this_pot_energies)))
            
            #iterate through real2mem and write NEW real index into mem2real for each surviving replica
            newRealIndex = 0
            for mem_i in all_real2mem_indices:
                if total_new_number_replicas[mem_i] > 0:
                    # 
                    all_mem2real_indices[mem_i] = newRealIndex
                    newRealIndex += total_new_number_replicas[mem_i]
                else:
                    all_mem2real_indices[mem_i] = -1 # mark as 'wrong' real index as it no longer should exist

            total_new_number_replicas = total_new_number_replicas.reshape(self.size, self.replicas_per_process)
            all_mem2real_indices = all_mem2real_indices.reshape(self.size, self.replicas_per_process)

            if 2 in DEBUG:
                # Saves what the energy histogram should look like after successful resampling
                energyHistogramOrig = dict()
                energyHistogram = dict()
                for i in range(self.replica):
                    energyHistogram[all_pot_energies[i]] = (energyHistogram[all_pot_energies[i]] if all_pot_energies[i] in energyHistogram else 0) + total_new_number_replicas.reshape(len(all_pot_energies))[i]
                    energyHistogramOrig[all_pot_energies[i]] = (energyHistogramOrig[all_pot_energies[i]] if all_pot_energies[i] in energyHistogramOrig else 0) + 1

            #if 0 in DEBUG:
            #    self.debug_file.write('T={}, new replica distribution: {}'.format(temp, total_new_number_replicas))
        else:
            total_new_number_replicas = None
            all_mem2real_indices = None

        # Broadcast new temperature to all nodes
        next_temp = self.comm.bcast(next_temp, root=0)#might be optimized

        # 2) reweight and resample the population from temp to the temperature found in 1) and rescale velocities to new temperature
        
        # distribute the resampled population (number of copies to be made) to single processes
        new_number_replicas = np.empty(self.replicas_per_process, dtype=int)

        # Todo: combine two Scatter calls into one
        self.comm.Scatter(all_mem2real_indices, self.real_indices, root=0)
        self.comm.Scatter(total_new_number_replicas, new_number_replicas, root=0)

        new_number_replicas -= 1 # number of descendents - 1 = number of copies that have to be made
        
        # rescaling the velocities for the replicas which survive
        rescale_factor = np.sqrt(next_temp/temp) #double check
        for sim in self.simulations[new_number_replicas >= 0]:
            sim.rescale_velocities(rescale_factor)
        
        if 4 in DEBUG:
            print("self.family_indices: " + str(self.family_indices))
            print("self.real_indices: " + str(self.real_indices))


        # resample population locally on each processor and write to new_order (w/o MPI)
        # needed_replica_indices contains indices local to node that will receive a new replica
        # remaining_replica_indices contains indices local to node that will have to be copied
        # new_number_replicas is updated
        needed_replica_indices, remaining_replica_indices = self.transfer_locally(new_number_replicas)

        # array containing number of copies to be made of local replicas that have to be copied further
        remaining_replica_counts = new_number_replicas[remaining_replica_indices]

        if 4 in DEBUG:
            print("needed_replica_indices: " + str(needed_replica_indices) +"\n" + "remaining_replica_indices: " + str(remaining_replica_indices) +"\n"+"remaining_replica_counts: "+str(remaining_replica_counts)+"\n")

        # calculates local imbalance (negative/positive: node receives/sends replicas from/to other threads)
        number_of_remaining_replicas = np.sum(new_number_replicas)

        self.comm.Barrier()

        # gather local imbalances at node's master thread
        if self.master_comm != MPI.COMM_NULL:
            machine_number_of_remaining_replicas = np.empty(self.threads_per_compute_units, dtype=int)
        else:
            machine_number_of_remaining_replicas = None
        self.machine_comm.Gather(sendbuf=number_of_remaining_replicas, recvbuf=(machine_number_of_remaining_replicas, 1), root=0)

        # master of node attempts to balance thread's imbalance within one node
        if self.master_comm != MPI.COMM_NULL:
            if 4 in DEBUG:
                print("machine_number_of_remaining_replicas: " + str(machine_number_of_remaining_replicas)+"\n")
            sends, receives = self.transfer(machine_number_of_remaining_replicas)
            if 4 in DEBUG:
                print("machine_number_of_remaining_replicas: " + str(machine_number_of_remaining_replicas)+"\n" + "sends: " + str(sends) + "\n" + "receives: " + str(receives) + "\n")

        else:
            sends, receives = (None, None)
        
        # master thread of each node sends to each slave where to receive from and where to send to 
        machine_sends = self.machine_comm.scatter(sends, root=0)
        machine_receives = self.machine_comm.scatter(receives, root=0)

        # send imbalance information of each node to global master thread 
        if self.master_comm != MPI.COMM_NULL:
            if self.rank != 0:
                all_number_of_remaining_replicas = None
            else:
                all_number_of_remaining_replicas = np.empty(self.replica // self.replicas_per_process, dtype=int)
            self.master_comm.Gather(sendbuf=machine_number_of_remaining_replicas, recvbuf=(all_number_of_remaining_replicas, self.threads_per_compute_units), root=0)

        # global imbalance is balanced by global master thread
        if self.rank == 0:
            if 4 in DEBUG:
                print("all_number_of_remaining_replicas: " + str(all_number_of_remaining_replicas)+"\n")
            sends, receives = self.transfer(all_number_of_remaining_replicas)
            if 4 in DEBUG:
                print("all_number_of_remaining_replicas: " + str(all_number_of_remaining_replicas)+"\n" + "sends: " + str(sends) + "\n" + "receives: " + str(receives) + "\n")
        
        # global master thread sends to each slave where to receive from and where to send to 
        global_sends = self.comm.scatter(sends, root=0)
        global_receives = self.comm.scatter(receives, root=0)

        # This should be the case as split orders by rank
        assert((self.rank // self.threads_per_compute_units) * self.threads_per_compute_units == self.rank-self.machine_comm.Get_rank())

        # concatenate send information from global master and from node's master
        total_sends = global_sends[:]
        for send in machine_sends:
            total_sends.append([send[0]+(self.rank-self.machine_comm.Get_rank()), send[1]])
        # concatenate receive information from global master and from node's master
        total_receives = global_receives[:]
        for receive in machine_receives:
            total_receives.append(receive+(self.rank-self.machine_comm.Get_rank()))
        
        self.comm.Barrier()

        if 4 in DEBUG:
            print("total_sends: " + str(total_sends) + "\n" + "total_receives: " + str(total_receives) + "\n")

        # store SendObject's in a list to save them from garbage collection
        send_data_objects = []
        # send copies to previously determined threads
        for send_info in total_sends:
            send_data_objects.append(self.SendObject(send_info))
            send_data_objects[-1].prepare_send_data(remaining_replica_indices, remaining_replica_counts, self.family_indices, self.real_indices, self.simulations, self.comm)

        # prepare to receive copies from previously determined threads
        total_receive_inf = self.prepare_send_information(total_receives, self.comm)
        self.comm.Barrier()

        
        rec_objects=[]



        ###COMPARE TWO VERSIONS!!!###

        # #start race condition version
        #indices = list(range(len(total_receive_inf))) #Need to make a list out of range for python3, otherwise delete does not work...
        #needed_replica_index_counter = 0
        #while indices:
        #    for i, index in enumerate(indices):
        #        numbers = total_receive_inf[index]
        #        print("NUMBER:", numbers)
        #        if True:
        #            for single_send_index, number in enumerate(numbers):
        #                rec_objects.append(self.ReceiveObject(number, needed_replica_indices[needed_replica_index_counter:], self.simulations))
        #                needed_replica_index_counter += number[0]
        #                rec_objects[-1].create_requests(single_send_index, total_receives[index], self.comm)
        #            del indices[i]
        #self.comm.Barrier()
        # #end race condition version

        #start deterministic version        
        
        deterministic = total_receive_inf[:]

        if 3 in DEBUG:##for measuring  communication overhead
            if self.rank==0:
                print("#rec_rank\trec_machine_index\tsend_rank\tsend_machine_index\tdegeneracy",flush=True)
            else:
                pass
            self.comm.Barrier()
            for deter in deterministic:
                for item in deter:
                    print('{} {} {} {} {}'.format(self.rank,self.rank//self.threads_per_compute_units,item[1]//self.replicas_per_process,(item[1]//self.replicas_per_process)//self.threads_per_compute_units,item[0]))

        
        # initiate receiving of data
        needed_replica_index_counter = 0
        for index,deter in enumerate(deterministic):
            for single_send_index, number in enumerate(deter):
                rec_objects.append(self.ReceiveObject(number, needed_replica_indices[needed_replica_index_counter:], self.simulations))
                needed_replica_index_counter += number[0]
                rec_objects[-1].create_requests(single_send_index, total_receives[index], self.comm)
                
        self.comm.Barrier()
        #end deterministic version

        # wait until data is received and update simulation objects and delete received data
        while rec_objects:
            for i, rec_object in enumerate(rec_objects):
                if rec_object.update_dest_sim_object(self.family_indices, self.real_indices, self.simulations):
                    del rec_objects[i]
        
        if 2 in DEBUG:
            # compares the energy histogram after the resampling step with what it should look like

            self.comm.Barrier()
            pot_energies = np.empty(self.replicas_per_process)
            for index, sim in enumerate(self.simulations):
                pot_energies[index] = sim.get_potential_energy()
            self.comm.Barrier()
            if self.rank == 0:
                all_pot_energies = np.empty(self.replica)
            else:
                all_pot_energies = None
            self.comm.Gather(sendbuf=pot_energies, recvbuf=(all_pot_energies, self.replicas_per_process), root=0)
            self.comm.Barrier()
            if self.rank == 0:
                energyHistogramComp = dict()
                for i in range(self.replica):
                    energyHistogramComp[all_pot_energies[i]] = (energyHistogramComp[all_pot_energies[i]] if all_pot_energies[i] in energyHistogramComp else 0) + 1
                
                for e in energyHistogram:
                    if energyHistogram[e] == 0:
                        continue
                    assert(e in energyHistogram)
                    assert(e in energyHistogramComp)
                    if energyHistogram[e] != energyHistogramComp[e]:
                        print(f"energy {e}: {energyHistogram[e]} vs {energyHistogramComp[e]}")

                        s = sorted(energyHistogram)
                        d = np.empty((len(s),4))
                        for i in range(len(s)):
                            d[i] = s[i],energyHistogramOrig[s[i]], energyHistogram[s[i]],energyHistogramComp[s[i]] if s[i] in energyHistogramComp else 0
                        print(d)
                        assert(False)

        # 3) perform decorrelating updates (MD or MC)
        self.simulation_steps_at_last_temp = 0
        simulation_steps_per_temp_orig = self.simulation_steps_per_temp
        while True:
            for sim in self.simulations:
                sim.start_sim(next_temp, self.simulation_steps_per_temp, self.gpu_sim_object)
            self.simulation_steps_at_last_temp += self.simulation_steps_per_temp
            self.comm.Barrier()
            if self.adaptiveNumUpdates:
                # Calculate all pot. energies and pass them to the master thread
                sendbuf = np.empty((self.replicas_per_process,2))
                for index, sim in enumerate(self.simulations):
                    sendbuf[index,0] = sim.get_potential_energy()
                    sendbuf[index,1] = self.real_indices[index]
                self.comm.Barrier()

                recvbuf = np.empty((self.replica,2)) if self.rank == 0 else None
                
                # get physical indices and generate real2mem_indices
                self.comm.Gather(sendbuf=sendbuf, recvbuf=(recvbuf, self.replicas_per_process*2), root=0)
                
                # Master thread finds next temperature such that histogram overlap criterion is satisfied
                if self.rank == 0:
                    all_pot_energies = recvbuf[:,0]
                    all_mem2real_indices = recvbuf[:,1].astype(int)
                    all_real2mem_indices = np.empty((self.replica),dtype=int)

                    #all_real2mem_indices = np.argsort(all_mem2real_indices) should do the same once all_mem2real_indices is correct
                    all_real2mem_indices[all_mem2real_indices] = np.arange(self.replica)
                    

                    Reff = Benchmark.calc_eff_pop_size(all_pot_energies[all_real2mem_indices], disable_warnings=True)

                    if Reff / self.replica < self.minEffPopSize and self.simulation_steps_at_last_temp / simulation_steps_per_temp_orig < self.maxAdaptiveNumUpdates:
                        self.simulation_steps_per_temp = np.math.ceil(1.1 * self.simulation_steps_per_temp)
                    else:
                        self.simulation_steps_per_temp = 0
                
                # Broadcast new temperature to all nodes
                self.simulation_steps_per_temp = self.comm.bcast(self.simulation_steps_per_temp, root=0)#might be optimized

                if self.simulation_steps_per_temp == 0:
                    self.simulation_steps_per_temp = simulation_steps_per_temp_orig
                    break

            else:
                break

        if 0 in DEBUG:
            #self.debug_file.write('family indices:{}\n'.format(self.family_indices))
            self.family_indices = np.array([self.get_global_process_from_local_process(i) for i in range(self.replicas_per_process)])
        return next_temp

    def finalize(self):
        """finalizes simulation, i.e. barrier sync and call of each simulation's finalize function"""
        self.comm.Barrier()
        for sim in self.simulations:
            sim.finalize()

        #if DEBUG:
            #self.debug_file.close()
        #self.outfile.close()
        
    def before_sim(self):
        '''
        Actions that should be performed on the 
        simulation before starting the pamd-scheme.
        '''
        for sim in self.simulations:
            sim.before_sim()

    def after_sim(self):
        '''
        Actions that should be performed on the 
        simulation after the pamd-scheme.
        '''
        for sim in self.simulations:
            sim.after_sim()

    def before_step(self):
        '''
        Actions that should be performed on the 
        simulation before running the intermediate
        MD equilibration.
        '''
        for sim in self.simulations:
            sim.before_step()

    def after_step(self):
        '''
        Actions that should be performed on the 
        simulation before running the intermediate
        MD equilibration.
        '''
        for sim in self.simulations:
            sim.after_step()
        
        
    def run(self, simulations):
        '''Run PAMD simulation, pass array of initial configurations'''
        #print("Setup run started",self.rank, flush=True)
        self._setup_run(simulations)
        #print("Setup run done",self.rank, flush=True)
        self.equilibrate()
        #print("Eq done",self.rank, flush=True)

        self.before_sim()
        self.sim_temp = self.start_temp
        while self.sim_temp > self.end_temp:
            #print("Before step",self.rank, flush=True)
            self.before_step()
            self.sim_temp = self.simulation_step(self.sim_temp)
            self.after_step()
            #print("After step",self.rank, flush=True)
        self.after_sim()
        self.finalize()

    def __del__(self):
        MPI.Finalize()



