Open pymol, goto "Builder", enter Sequence. Explicitly start with Acetyl and end with N-Methyl!

Save as PDB: File -> Export Molecule. Save as "inputFromPyMol.pdb"

Rename NME to NAC in PDB to get pdb2gmx to work... Only needed for OPLS/AA... Save as "inputFromPyMolRenamedNME.pdb"

Translate ".pdb" to ".gro" (coordinates file) and ".top" (topology file). For this call:

~/miniconda3/bin/gmx pdb2gmx -f inputFromPyMolRenamedNME.pdb -ter -ignh

Somehow need to ignore Hydrogen (by -ignh).. (because they may not be named exactly like the force-field needs it).

In "pdb2gmx" choose:
OPLS-AA/L as force-field (15).
TIP3P as Water (3).
None as end (already done in PyMol; 3), for both ends.

This gives you topol.top, conf.gro, posre.itp!

You may want to run an energy minimization here already. Details on how to do it "in general" are below. Suggestion, use following parameters:

"
; minim.mdp - used as input into grompp to generate em.tpr
; Parameters describing what to do, when to stop and what to save
integrator  = l-bfgs         ; Algorithm (steep = steepest descent minimization)
emtol       = -1000.0        ; Stop minimization when the maximum force < 1000.0 kJ/mol/nm
emstep      = 1          ; Minimization step size
nsteps      = 500000         ; Maximum number of (minimization) steps to perform

; Parameters describing how to find the neighbors of each atom and how to calculate the interactions
nstlist         = 1         ; Frequency to update the neighbor list and long range forces
cutoff-scheme   = Verlet    ; Buffered neighbor searching
ns_type         = grid      ; Method to determine neighbor list (simple, grid)
coulombtype     = PME       ; Treatment of long range electrostatic interactions
rcoulomb        = 1.0       ; Short-range electrostatic cut-off
rvdw            = 1.0       ; Short-range Van der Waals cut-off
pbc             = xyz       ; Periodic Boundary Conditions in all 3 dimensions
"

Now we want to generate a periodic box, add solvent, and neutralize the system:

1) Generate Box:

~/miniconda3/bin/gmx editconf -f conf.gro -o conf_boxed.gro -c -bt cubic -box 3.63

"-c": center protein
"-bt": triclinic is a triclinic box, cubic is a rectangular box with all sides equal dodecahedron represents a rhombic dodecahedron and octahedron is a truncated octahedron
"-box": <vector> (0 0 0) Box vector lengths (a,b,c). requires only one value for a cubic, rhombic dodecahedral, or truncated octahedral box.

This gives new configuration with box-vectors and recaluculated positions "conf_boxed.gro".

2) Solvate:

~/miniconda3/bin/gmx solvate -cp conf_boxed.gro -cs spc216.gro -o conf_solvated.gro -p topol.top

Using "spc216.gro" which is a generic equilibrated 3-point solvent model. Can be used for SPC, SPC/E, or TIP3P, since all are three-point water models.
Returns "conf-solvated.gro" and "topol.top" which are now modified to include water.

3) Neutralize:

We now have a charged protein; this should be neutralized. For this we use "gmx genion" which replaces water molecules with the ions specified by the user. For this one needs a run input file (".tpr"), which can be produced by "grompp". To generate the ".tpr", we need an ".mdp" loading the coordinates and topology. We will use "ions.mdp":

"
; ions.mdp - used as input into grompp to generate ions.tpr
; Parameters describing what to do, when to stop and what to save
integrator  = steep         ; Algorithm (steep = steepest descent minimization)
emtol       = 1000.0        ; Stop minimization when the maximum force < 1000.0 kJ/mol/nm
emstep      = 0.01          ; Minimization step size
nsteps      = 50000         ; Maximum number of (minimization) steps to perform

; Parameters describing how to find the neighbors of each atom and how to calculate the interactions
nstlist         = 1         ; Frequency to update the neighbor list and long range forces
cutoff-scheme	= Verlet    ; Buffered neighbor searching 
ns_type         = grid      ; Method to determine neighbor list (simple, grid)
coulombtype     = cutoff    ; Treatment of long range electrostatic interactions
rcoulomb        = 1.0       ; Short-range electrostatic cut-off
rvdw            = 1.0       ; Short-range Van der Waals cut-off
pbc             = xyz       ; Periodic Boundary Conditions in all 3 dimensions
"

and call:

~/miniconda3/bin/gmx grompp -f ions.mdp -c conf_solvated.gro -p topol.top -o ions.tpr

This gives a binary file "ions.tpr".

And finally generate the ions:

~/miniconda3/bin/gmx genion -s ions.tpr -o conf_solvated_ions.gro -p topol.top -neutral

Choose solvent to apply ions (13). Default is to use "NA" and "CL" to adapt a neutral system. Alternatively specify "-pname NA" or "-nname CL".

4) May want to energy minimize before starting and MD to avoid steric clashes or inappropriate geometry. Can also be done in OpenMM.

For this use "minim.mdp":

"
; minim.mdp - used as input into grompp to generate em.tpr
; Parameters describing what to do, when to stop and what to save
integrator  = steep         ; Algorithm (steep = steepest descent minimization)
emtol       = -1000.0        ; Stop minimization when the maximum force < 1000.0 kJ/mol/nm
emstep      = 0.01          ; Minimization step size
nsteps      = 5000         ; Maximum number of (minimization) steps to perform

; Parameters describing how to find the neighbors of each atom and how to calculate the interactions
nstlist         = 1         ; Frequency to update the neighbor list and long range forces
cutoff-scheme   = Verlet    ; Buffered neighbor searching
ns_type         = grid      ; Method to determine neighbor list (simple, grid)
coulombtype     = PME       ; Treatment of long range electrostatic interactions
rcoulomb        = 1.0       ; Short-range electrostatic cut-off
rvdw            = 1.0       ; Short-range Van der Waals cut-off
pbc             = xyz       ; Periodic Boundary Conditions in all 3 dimensions
"

Assembly binary input:

~/miniconda3/bin/gmx grompp -f minim.mdp -c conf_solvated_ions.gro -p topol.top -o em.tpr -maxwarn 1

And call with:

~/miniconda3/bin/gmx mdrun -v -deffnm em

This will give you 4 files:

em.log: log-file
em.edr: binary energy file
em.trr: binary trajectory file
em.gro: energy-minimized structure

Use em.gro in OpenMM

For detailed information from which this guide was adapted see "tutorial/MD_basic-hands-on-instructions.pdf".