import numpy as np

filename = "radius_vs_coordination_python.dat"
temp = 270
k_B = 0.0019872041 #this is the value in kcal/mol/K
#k_B = 0.0083144621  #this is the value in kJ/mol/K

x_bins = 50
y_bins = 50

x_row = 1
y_row = 0

data = np.loadtxt(filename)

hist, xedges, yedges = np.histogram2d(data[:,x_row],data[:,y_row],bins=(x_bins,y_bins))

hist = -k_B*temp*np.log(hist)

for xidx,line in enumerate(hist):
    for yidx,val in enumerate(line):
        print((xedges[xidx+1]-xedges[xidx])/2.0+xedges[xidx],(yedges[yidx+1]-yedges[yidx])/2.0+yedges[yidx], val)
    print()
