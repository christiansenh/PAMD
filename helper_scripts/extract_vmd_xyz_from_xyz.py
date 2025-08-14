import numpy as np
from itertools import cycle
from collections import namedtuple
import sys

file_string = sys.argv[1]

def read_xyz(fin):
    """ read a xyz file from file handle
    Parameters
    ----------
    fin : file handle
        file to read from
    Returns
    -------
    fin : open file
    xyz : namedtuple
        returns a named tuple with coords, title and list of atomtypes.
    See Also
    --------
    write_xyz
    """
    natoms = int(fin.readline())
    title = fin.readline()[:-1]
    coords = np.zeros([natoms, 3], dtype="float64")
    atomtypes = []
    for x in coords:
        line = fin.readline().split()
        atomtypes.append(line[0])
        x[:] = list(map(float, line[1:4]))

    return namedtuple("XYZFile", ["coords", "title", "atomtypes"]) \
(coords, title, atomtypes)

def write_xyz(fout, coords, title="", atomtypes=("A",)):
    """ write a xyz file from file handle
    Writes coordinates in xyz format. It uses atomtypes as names. The list is
    cycled if it contains less entries than there are coordinates,
    One can also directly write xyz data which was generated with read_xyz.
    >>> xx = read_xyz("in.xyz")
    >>> write_xyz(open("out.xyz", "w"), *xx)
    Parameters
    ----------
    fout : an open file
    coords : np.array
        array of coordinates
    title : title section, optional
        title for xyz file
    atomtypes : iteratable
        list of atomtypes.
    See Also
    --------
    read_xyz
    """
    fout.write("%d\n%s\n" % (coords.size / 3, title))
    for x, atomtype in zip(coords.reshape(-1, 3), cycle(atomtypes)):
        fout.write("%s %.18g %.18g %.18g\n" % (atomtype, x[0], x[1], x[2]))	

raw_atoms='''#name  bond_type    mass    charge   ptype       sigma        epsilon
S1	6      32.00600    -0.1496      A    3.55000       0.250 
C1	6      12.01100     0.0748      A    3.55000       0.070
C2	6      12.01100    -0.1817      A    3.55000       0.070
C3	6      12.01100    -0.1412      A    3.55000       0.070
C4	6      12.01100     0.0617      A    3.50000       0.066
C5	6      12.01100    -0.1200      A    3.50000       0.066
C6	6      12.01100    -0.1800      A    3.50000       0.066
H1	6       1.00800     0.1817      A    2.42000       0.030
H2	6       1.00800     0.2160      A    2.42000       0.030
H3	6       1.00800     0.0600      A    2.50000       0.030'''
atoms=np.array([i.split() for i in raw_atoms.split('\n')[1:]])[:,0]
clean=[i[0] for i in atoms]
print(atoms,clean)
dix={}
for i,atom in enumerate(clean):
    dix.update({i+1:atom})
print(dix)

file = open(file_string,"r")
xyz_file = read_xyz(file)
for idx,type in enumerate(xyz_file[2]):
    xyz_file[2][idx]=dix[int(type)]
write_xyz(open("VMD"+file_string,"w"),xyz_file[0],xyz_file[1],xyz_file[2])

while xyz_file:
    xyz_file = read_xyz(file)
    for idx,type in enumerate(xyz_file[2]):
        xyz_file[2][idx]=dix[int(type)]
    write_xyz(open("VMD"+file_string,"a"),xyz_file[0],xyz_file[1],xyz_file[2])

#print(xyz_file)
#xyz_file = read_xyz(file)
#print(xyz_file)



