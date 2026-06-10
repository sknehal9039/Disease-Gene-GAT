from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import random
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("output.csv")

diseases = df.iloc[:, 0].unique()
genes = df["Gene ID"].unique()

all_nodes = list(diseases) + list(genes)

node_to_idx = {
    node: idx
    for idx, node in enumerate(all_nodes)
}

# -----------------------------
# Positive edges
# -----------------------------
positive_edges = []

for _, row in df.iterrows():

    d = node_to_idx[row.iloc[0]]
    g = node_to_idx[row["Gene ID"]]

    positive_edges.append([d, g])

# -----------------------------
# Negative edges
# -----------------------------
positive_set = set(
    tuple(edge) for edge in positive_edges
)

negative_edges = []

while len(negative_edges) < len(positive_edges):

    d = node_to_idx[random.choice(diseases)]
    g = node_to_idx[random.choice(genes)]

    if (d, g) not in positive_set:
        negative_edges.append([d, g])

# -----------------------------
# Graph structure
# -----------------------------
edge_list = []

for edge in positive_edges:

    edge_list.append(edge)
    edge_list.append([edge[1], edge[0]])

edge_index = torch.tensor(
    edge_list,
    dtype=torch.long
).t().contiguous()

x = torch.randn(
    len(all_nodes),
    16
)

data = Data(
    x=x,
    edge_index=edge_index
)

# -----------------------------
# Labels
# -----------------------------
all_edges = positive_edges + negative_edges

labels = (
    [1] * len(positive_edges)
    +
    [0] * len(negative_edges)
)

edge_pairs = torch.tensor(
    all_edges,
    dtype=torch.long
)

labels = torch.tensor(
    labels,
    dtype=torch.float
)

# -----------------------------
# GAT Model
# -----------------------------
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

    def encode(self, x, edge_index):

        x = self.gat1(x, edge_index)
        x = F.elu(x)

        x = self.gat2(x, edge_index)

        return x

    def decode(self, z, edge_pairs):

        src = z[edge_pairs[:, 0]]
        dst = z[edge_pairs[:, 1]]

        return (src * dst).sum(dim=1)

# -----------------------------
# Training
# -----------------------------
model = GAT()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

for epoch in range(50):

    model.train()

    optimizer.zero_grad()

    z = model.encode(
        data.x,
        data.edge_index
    )

    pred = model.decode(
        z,
        edge_pairs
    )

    loss = F.binary_cross_entropy_with_logits(
        pred,
        labels
    )

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:

        print(
            f"Epoch {epoch} Loss {loss.item():.4f}"
        )

print("\nTraining Finished!")
# -----------------------------
# Evaluation
# -----------------------------
model.eval()

with torch.no_grad():

    z = model.encode(
        data.x,
        data.edge_index
    )

    pred = model.decode(
        z,
        edge_pairs
    )

    probabilities = torch.sigmoid(pred)

    predictions = (
        probabilities > 0.5
    ).int()

accuracy = accuracy_score(
    labels.numpy(),
    predictions.numpy()
)

precision = precision_score(
    labels.numpy(),
    predictions.numpy()
)

recall = recall_score(
    labels.numpy(),
    predictions.numpy()
)

f1 = f1_score(
    labels.numpy(),
    predictions.numpy()
)

print("\n===== RESULTS =====")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")