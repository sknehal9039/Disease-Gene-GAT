import torch
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
import torch.nn.functional as F

# Load data
df = pd.read_csv("output.csv")

# Create nodes
diseases = df.iloc[:, 0].unique()
genes = df["Gene ID"].unique()

all_nodes = list(diseases) + list(genes)

node_to_idx = {
    node: idx
    for idx, node in enumerate(all_nodes)
}

# Create graph edges
edge_list = []

for _, row in df.iterrows():

    d = node_to_idx[row.iloc[0]]
    g = node_to_idx[row["Gene ID"]]

    edge_list.append([d, g])
    edge_list.append([g, d])

edge_index = torch.tensor(
    edge_list,
    dtype=torch.long
).t().contiguous()

# Node features
x = torch.randn(len(all_nodes), 16)

data = Data(
    x=x,
    edge_index=edge_index
)

# GAT Model
class GAT(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.gat1 = GATConv(
            16,
            8,
            heads=2
        )

        self.gat2 = GATConv(
            16,
            8,
            heads=1
        )

    def forward(self, x, edge_index):

        x = self.gat1(x, edge_index)
        x = F.elu(x)

        x = self.gat2(x, edge_index)

        return x

model = GAT()

# Generate embeddings
embeddings = model(
    data.x,
    data.edge_index
)

print("Embeddings shape:", embeddings.shape)

# Example prediction
disease_node = 0
gene_node = 600

score = torch.sigmoid(
    (embeddings[disease_node] * embeddings[gene_node]).sum()
)

print("Prediction Score:", score.item())