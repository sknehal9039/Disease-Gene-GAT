import pandas as pd
import networkx as nx

# Load dataset
df = pd.read_csv("output.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())

# Build graph
G = nx.Graph()

for _, row in df.iterrows():

    disease = "D_" + str(row[df.columns[0]])
    gene = "G_" + str(row["Gene ID"])

    G.add_edge(disease, gene)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

disease = "D_" + str(row[df.columns[0]])
disease = "D_1"

gene = "G_" + str(row["Gene ID"])
gene = "G_101"
G.add_edge(disease, gene)