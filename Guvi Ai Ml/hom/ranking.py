import networkx as nx

#------------------------------------------------------------------------------
# Create a directed graph (who links to whom)
#------------------------------------------------------------------------------
G = nx.DiGraph()

#------------------------------------------------------------------------------
# Add edges: (Source, Target)
# Page A links to B and C; Page B links to C; Page C links to A
#------------------------------------------------------------------------------
edges = [('A', 'B'), ('A', 'C'), ('B', 'C'), ('C', 'A')]
G.add_edges_from(edges)

#------------------------------------------------------------------------------
# Calculate PageRank
# alpha=0.85 is the standard damping factor (probability of staying on page)
#------------------------------------------------------------------------------
pagerank_scores = nx.pagerank(G, alpha=0.85)

#------------------------------------------------------------------------------
# Sort and display
#------------------------------------------------------------------------------
ranked_pages = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)
for page, score in ranked_pages:
    print(f"Page {page}: {score:.4f}")
