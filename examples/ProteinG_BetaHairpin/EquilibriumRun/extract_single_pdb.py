import sys

filename = sys.argv[1]

conect_string = ""
counter=0
with open(filename,"r") as file:
    output = ""
    for line in file:
        if "CONECT" in line:
            conect_string += line
            continue
        if "ENDMDL" in line:
            with open("model_{}.pdb".format(counter),"w") as out_file:
                out_file.write(output)
                output=""
                counter += 1
        else:
            output += line
for c in range(counter):
    with open("model_{}.pdb".format(c),"a") as out_file:
        out_file.write(conect_string)

