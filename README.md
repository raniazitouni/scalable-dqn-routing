# Scalable DQN Routing

**How can a Deep Q-Network (DQN) keep routing packets well when the network grows from 10 to 50 nodes?**

An agent forwards one packet from node to node until it reaches its destination, with as little delay as possible. We compare seven DQN variants on networks of 10, 20 and 50 nodes.

The full study is in the [report (PDF, in French)](report/rapport.pdf).

## Key results

Results on the 50-node network, averaged over 3 training seeds and 1,000 test episodes per seed:

| Variant | Based on | Idea | Delivered | Gap to optimal | Training time (CPU) |
|---|---|---|---:|---:|---:|
| V0 Basic DQN | – | One output per node, valid or not | 25.6% | 30.1% | 3 min |
| **V1 Masking** | V0 | Only neighbours can be chosen | **99.5%** | **3.4%** | **3 min** |
| V2 Neighbour slots | V1 | One output per neighbour | 87.9% | 13.6% | 8 min |
| V3 Embeddings | V2 | Learned vector for each node | 87.5% | 23.0% | 9 min |
| V4 Dueling | V1 | Separate state value and action advantage | 99.0% | 3.7% | 7 min |
| V5 Zones | V1 | Choose a zone, then a neighbour in it | 95.9% | 5.6% | 10 min |
| **V6 GNN** | V1 | Pass messages over the graph | **99.97%** | **1.3%** | **9.3 h** |

*Gap to optimal* is the extra delay compared with the best possible path, measured on delivered packets only. Lower is better.

- **V1 is the best trade-off:** masking invalid actions fixes most of the problem at no extra training cost.
- **V6 is the most accurate**, but takes far longer to train.
- **V6 can be reused on other networks:** trained on 50 nodes, it still delivers at least 98% of packets on the unseen networks we tested, without retraining. Trained on 10 nodes, it delivers only 36% on 50 nodes.

![Comparison of the variants by network size (labels in French)](results/figures/comparaison_variantes.png)

## How it works

- **Network:** a fixed Watts–Strogatz graph with about 4 neighbours per node.
- **Delay of a link:** `base latency × (1 + load)`. The load is drawn at the start of each episode.
- **The agent sees:** the current node, the destination, the load of neighbouring links and the number of steps taken.
- **Reward:** `−delay / 10` for a valid hop, `−2` for an invalid one. An episode ends on delivery or after 64 steps.
- **Baselines:** Dijkstra on base latencies, and an oracle that knows the real delays (the optimal path).

Each variant trains for 300,000 steps per run. The simulation routes one packet at a time, so it does not model queues or congestion.

## Project structure

```
colab_training.ipynb   all the code: environment, agents, tests, training, figures
results/               63 final runs (7 variants × 3 sizes × 3 seeds), tables and figures
report/rapport.pdf     full report (French)
docs/                  progress notes, project brief and research notes
livrables/             copy of the course submission
```

## Run it

You need Python 3.10 or newer. No GPU is required.

```bash
git clone https://github.com/raniazitouni/scalable-dqn-routing.git
cd scalable-dqn-routing
pip install torch numpy "gymnasium>=1.0" "networkx>=3.2" "matplotlib>=3.8" pandas jupyter
jupyter notebook colab_training.ipynb
```

Then run all the cells. By default **nothing is retrained**: the notebook loads the saved results, runs its checks and rebuilds the tables and figures.

To train a variant, run the notebook up to section 9, then add a cell such as:

```python
# V1, 10 nodes, seed 1: a few minutes. Saved in "trial/", so results/ is untouched.
lancer(['v1'], tailles=[10], graines=[1], dossier='trial')
```

## Limitations

- Training times come from different machines, so treat them as rough figures.
- The original V4 code was not kept. The V4 class in the notebook is a reconstruction, and its results come from the original version.

## Team

Rania Zitouni, Fatma Salhi, Sarah Hasnaoui, Nadine Bousdjira and Meyssem Chekman.

Artificial Intelligence project, Master SIQ, ESI Algiers.
