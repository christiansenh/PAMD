for i in range(0,48*400):
    with open("{}trajectory_short.pdb".format(i)) as f:
        write=False
        counter=0
        for line in f:
            if "MODEL" in line:
                write=True
                out_file = open("combined{}.pdb".format(counter),"a")
                out_file.write("MODEL\t{}\n".format(i))
                continue
            if "TER     257" in line:
                write=False
                counter += 1
                out_file.write(line)
                out_file.write("ENDMDL\n")
                out_file.close()
            if write:
                out_file.write(line)
