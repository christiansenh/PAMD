from Bio.PDB import *
import numpy as np

contact_map_between = ["H","O"]
num_residues_inbetween=2
filename = "combined54.pdb"

def a_ij(atom1,atom2):
    r_ij = atom1 - atom2
    #np.sqrt(np.sum(((atom1-atom2)**2)))
    #print(r_ij)
    d_0= 2.5
    return (1-(r_ij/d_0)**6)/(1-(r_ij/d_0)**12)

parser = PDBParser()
structure = parser.get_structure('system', filename)

ppb=PPBuilder()

for model in structure:
    for pp in ppb.build_peptides(model):
        for dih in pp.get_phi_psi_list():
            pass#print(dih)
        ca_atoms = pp.get_ca_list()
        rg = 0
        for atom1 in ca_atoms:
            for atom2 in ca_atoms:
                rg += (atom1-atom2)**2
        rg /= 2*len(ca_atoms)**2
        rg = np.sqrt(rg)
        #print(np.sum([atom.get_coord() for atom in pp.get_ca_list()]))#get_sequence())
        #print(
    for chain in model:
        first_group = []
        second_group = []
        for idx_res,residue in enumerate(chain):
            for atom in residue:
                if atom.get_id() == contact_map_between[0]:
                    first_group.append(atom)
                if atom.get_id() == contact_map_between[1]:
                    second_group.append(atom)
        map = np.zeros((len(first_group),len(second_group)),dtype=np.double)
        for idx1,atom1 in enumerate(first_group):
            for idx2,atom2 in enumerate(second_group):
                res1 = atom1.get_parent().get_id()[1]
                res2 = atom2.get_parent().get_id()[1]
                if np.abs(res2-res1)>num_residues_inbetween:
                    map[idx1][idx2] = a_ij(atom1,atom2)
        print(rg, np.sum(map))
