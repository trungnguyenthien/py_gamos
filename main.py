import g4dcm

print("Hello, World!")

reader = g4dcm.Reader()
reader.read_file("sampleData/phantom1.g4dcm")
reader.print_info()