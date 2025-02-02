import matplotlib.pyplot as plt
import networkx as nx

class Node():
    def __init__(self, bandits):
        self.bandits = bandits
        self.test = None
        self.left = None
        self.right = None

class Node():
    def __init__(self, bandits):
        self.bandits = bandits
        self.test = None
        self.left = None
        self.right = None

def plot_tree(root, ax=None, pos=None, parent=None, label=None, level=0, x=0, width=1, depth=0):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.5, 11))  # US Letter size
        ax.set_axis_off()
    
    if pos is None:
        pos = {}
    
    node_label = f"{root.bandits}"  # Label inside the node
    pos[root] = (x, -level)
    
    if parent is not None:
        ax.annotate("", xy=pos[parent], xytext=pos[root],
                    arrowprops=dict(arrowstyle="->", lw=1.5))
        if label is not None:
            mid_x = (pos[parent][0] + pos[root][0]) / 2
            mid_y = (pos[parent][1] + pos[root][1]) / 2
            ax.text(mid_x, mid_y, label, ha='center', va='center', fontsize=12, 
                    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.2'))
    
    ax.text(x, -level, node_label, ha='center', va='center', fontsize=14, fontweight='bold',
            bbox=dict(facecolor='lightblue', edgecolor='black', boxstyle='round,pad=0.4'))
    
    child_width = width / 2
    if root.left:
        plot_tree(root.left, ax, pos, root, root.test, level+1, x - child_width, child_width, depth+1)
    if root.right:
        plot_tree(root.right, ax, pos, root, root.test, level+1, x + child_width, child_width, depth+1)
    
    return ax

# Example usage:
if __name__ == "__main__":
    root = Node("Decision")
    root.test = "x > 5"
    root.left = Node("Class A")
    root.right = Node("Class B")
    root.left.test = "y < 3"
    root.left.left = Node("A1")
    root.left.right = Node("A2")
    root.right.left = Node("B1")
    root.right.right = Node("B2")
    
    ax = plot_tree(root)
    plt.savefig("decision_tree.pdf", format="pdf", bbox_inches="tight", dpi=300)
    plt.show()