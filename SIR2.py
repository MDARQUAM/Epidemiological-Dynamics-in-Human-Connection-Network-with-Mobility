import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os

def dS_dt(S, I, beta, total_influence):
    return -beta * S * total_influence

def dI_dt(S, I, beta, total_influence, mu):
    return beta * S * total_influence - mu * I

def dR_dt(I, mu):
    return mu * I

def update_positions(positions, dimensions, velocity, num_nodes_to_move):
    ndim = len(dimensions)
    new_positions = np.empty_like(positions)

    # Select random nodes to move
    nodes_to_move = np.random.choice(len(positions), num_nodes_to_move, replace=False)

    for i in range(len(positions)):
        if i in nodes_to_move:
            while True:
                z1 = positions[i]
                z2 = np.random.rand(ndim) * np.array(dimensions)
                d = np.sqrt(np.sum((z2 - z1)**2) / np.sum(np.array(dimensions)**2))

                if np.random.rand() < d * velocity:
                    break

            new_positions[i] = z2
        else:
            new_positions[i] = positions[i]

    return new_positions, nodes_to_move

def plot_mobility(old_positions, new_positions, moved_nodes, infected_nodes, G, filename):

    plt.figure(figsize=(12, 12))

    for i in range(len(old_positions)):
        if i in infected_nodes:
            plt.plot(new_positions[i][0], new_positions[i][1], 'ro')  # Mark infected nodes in red
        elif i in moved_nodes:
            plt.plot(new_positions[i][0], new_positions[i][1], 'go')  # Mark moved nodes in green
        else:
            plt.plot(old_positions[i][0], old_positions[i][1], 'bo')  # Unmoved nodes in blue
            plt.plot(new_positions[i][0], new_positions[i][1], 'bo')

    # Highlight edges connected to infected nodes
    for u, v in G.edges():
        if u in infected_nodes or v in infected_nodes:
            plt.plot([new_positions[u][0], new_positions[v][0]], [new_positions[u][1], new_positions[v][1]], 'r-')  # Red for edges connected to infected nodes
            
    plt.savefig(filename)
    plt.close() 

def plot_SIR(S_over_time, I_over_time, R_over_time, iteration, start_time, filename):
    # Plot the S, I, R over time
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(start_time, start_time + len(S_over_time))
    plt.plot(time_steps, S_over_time, label="Susceptible", color='blue')
    plt.plot(time_steps, I_over_time, label="Infected", color='red')
    plt.plot(time_steps, R_over_time, label="Recovered", color='green')
    plt.xlabel("Time Step")
    plt.ylabel("Number of Individuals")
    plt.title(f"SIR Model Over Time - Iteration {iteration}")
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()

def combine_SIR_graphs(all_S, all_I, all_R, filename):
    # Combine all SIR graphs into a single plot
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(len(all_S))

    plt.plot(time_steps, all_S, label="Susceptible", color='blue')
    plt.plot(time_steps, all_I, label="Infected", color='red')
    plt.plot(time_steps, all_R, label="Recovered", color='green')

    plt.xlabel("Time Step")
    plt.ylabel("Number of Individuals")
    plt.title("Combined SIR Model Over All Iterations (0-50)")
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.clf()

def calculate_R0(beta, mu, G, positions, r_threshold, sigma):
    N = len(G.nodes())
    avg_degree = np.mean([d for n, d in G.degree()])
    distance_influence = 0

    for i in range(N):
        for j in range(N):
            if i != j:
                distance = np.linalg.norm(positions[i] - positions[j])
                if distance <= r_threshold:
                    distance_influence += np.exp(- (distance ** 2) / (2 * sigma ** 2))

    # R0 calculation based on the provided formula
    R0 = (beta / mu) * (1 / avg_degree) * (distance_influence / N)

    return R0


def load_positions_from_file(position_file):
    # Load positions from the specified file
    positions = []
    with open(position_file, 'r') as f:
        next(f)  # Skip header line
        for line in f:
            _, x, y = line.strip().split()  # Parse the file line
            positions.append([float(x), float(y)])  # Append x, y as a float list

    return np.array(positions)


def calculate_critical_infection_rate_with_file(mu, G, position_file, d_threshold, sigma):
    # Load positions from file
    positions = load_positions_from_file(position_file)

    N = len(G.nodes())
    avg_degree = np.mean([d for n, d in G.degree()])
    distance_influence_sum = 0

    # Calculate the distance influence based on the nodes' positions
    for i in range(N):
        distance_influence_sum += np.exp(- (d_threshold ** 2) / (2 * sigma ** 2))

    pairwise_distance_sum = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                distance = np.linalg.norm(positions[i] - positions[j])
                pairwise_distance_sum += np.exp(- (distance ** 2) / (2 * sigma ** 2))

    # Calculate the critical infection rate (βcritical)
    beta_critical = (mu * avg_degree) / (N * distance_influence_sum * (1 / N) * pairwise_distance_sum)

    return beta_critical


def calculate_critical_infection_rate(mu, G, positions, d_threshold, sigma):
    N = len(G.nodes())
    avg_degree = np.mean([d for n, d in G.degree()])
    distance_influence_sum = 0

    # Calculate the distance influence based on the nodes' positions
    for i in range(N):
        distance_influence_sum += np.exp(- (d_threshold ** 2) / (2 * sigma ** 2))

    pairwise_distance_sum = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                distance = np.linalg.norm(positions[i] - positions[j])
                pairwise_distance_sum += np.exp(- (distance ** 2) / (2 * sigma ** 2))

    # Calculate the critical infection rate (βcritical)
    beta_critical = (mu * avg_degree) / (N * distance_influence_sum * (1 / N) * pairwise_distance_sum)

    return beta_critical


def plot_Bcritical_vs_radius(r_values, critical_values):
    # Plotting the graph using the passed `critical_values`
    plt.figure(figsize=(10, 6))
    plt.plot(r_values, critical_values, marker='o', color='b')
    plt.xlabel("Radius (r)")
    plt.ylabel("Critical Infection Rate (βcritical)")
    plt.title("Bcritical vs Radius")
    plt.grid(True)
    plt.savefig(f"Beta_critical_vs_Radius.png")
    plt.close()



def save_positions_to_file(positions, iteration, current_dir):
    position_filename = os.path.join(current_dir, f"positions_iteration_{iteration}.txt")
    with open(position_filename, 'w') as f:
        f.write("i     x     y\n")  # Add headers for clarity
        N = len(positions)
        for i in range(N):
            x, y = positions[i]  # Extract x and y coordinates from positions
            f.write(f"{i}     {x:.4f}     {y:.4f}\n")



def plot_combined_infection_over_time(all_I_over_time, iterations, filename):
    # Plot the infection over time for all iterations
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(len(all_I_over_time))
    plt.plot(time_steps, all_I_over_time, label="Infected", color='red')

    # Add vertical lines to indicate iteration breaks
    for i in range(1, iterations):
        plt.axvline(x=i * 10, color='gray', linestyle='--')  # Assuming each iteration has 10 time steps

    plt.xlabel("Time Step")
    plt.ylabel("Number of Infected Individuals")
    plt.title("Combined Infection Over Time Across All Iterations")
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.clf()

def plot_infection_vs_beta_critical(critical_values, max_I_per_iteration, filename):
    plt.figure(figsize=(10, 6))
    plt.plot(critical_values, max_I_per_iteration, marker='o', color='r')
    plt.xlabel("Critical Infection Rate (βcritical)")
    plt.ylabel("Maximum Infected Individuals")
    plt.title("Infection vs βcritical")
    plt.grid(True)
    plt.savefig(filename)
    plt.clf()

# def plot_combined_R0_over_time(R0_over_time, iterations):
#     plt.figure(figsize=(10, 6))
#     time_steps = np.arange(len(R0_over_time))
#     plt.plot(time_steps, R0_over_time, label="R0", color='purple')

#     for i in range(1, iterations):
#         plt.axvline(x=i * 10, color='gray', linestyle='--')

#     plt.xlabel("Time Step")
#     plt.ylabel("R0 Value")
#     plt.title("Combined R0 Over Time Across All Iterations")
#     plt.legend()
#     plt.grid(True)
#     plt.show()


def plot_continuous_R0_over_time(R0_over_time, filename):
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(len(R0_over_time))

    # Plot continuous R0 over time
    plt.plot(time_steps, R0_over_time, label="R0", color='purple')

    # Labels, title, and grid
    plt.xlabel("Time Step")
    plt.ylabel("R0 Value")
    plt.title("Continuous R0 Over Time")
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.clf()

def generate_network(N, velocity, trest, tmove, dimensions, pstat, r_values, nodes_to_move_list):
    mu = 0.1  # Recovery rate
    d_threshold = 5  # Distance threshold
    sigma = 1.0  # Standard deviation for distance influence

    ndim = len(dimensions)

    positions = np.random.rand(N, ndim) * np.array(dimensions)

    # Create a graph object using NetworkX
    G = nx.Graph()

    # Add nodes to the graph
    G.add_nodes_from(range(N))

    # Initialize 10 random nodes as infected
    initial_infected_nodes = set(np.random.choice(N, 10, replace=False))
    infected_nodes = set(initial_infected_nodes)  # Copy the initial infected nodes

    # Initialize SIR state variables
    S = np.ones(N)  # Initially all nodes are susceptible
    I = np.zeros(N)
    R = np.zeros(N)
    I[list(initial_infected_nodes)] = 1
    S[list(initial_infected_nodes)] = 0

    # Get current directory path
    current_dir = os.getcwd()

    total_S_over_time_all = []
    total_I_over_time_all = []
    total_R_over_time_all = []
    all_I_over_time = []
    max_I_per_iteration = []
    all_R0_over_time = []


    # Set the loop to run for only 5 iterations
    for iteration, (r, num_nodes_to_move) in enumerate(zip(r_values, nodes_to_move_list), 1):
        print("\nIteration {}: r = {:.2f}".format(iteration, r))  # Print value of r

        # Update node positions
        old_positions = positions
        positions, moved_nodes = update_positions(positions, dimensions, velocity, num_nodes_to_move)

        # Update connections based on r and infect new nodes
        for i in range(N):
            d = np.sqrt(np.sum((positions - positions[i])**2, axis=1))
            contacts = [n for n in np.where(d <= r)[0] if n != i]

            if i in infected_nodes:
                infected_nodes.update(contacts)  # Infect nodes that come into contact with infected nodes

            for contact in contacts:
                G.add_edge(i, contact)

        # Save edge list for the current iteration in the current directory
        # edge_list_filename = os.path.join(current_dir, f"edge_list_iteration_{iteration}.txt")
        # with open(edge_list_filename, 'w') as f:
        #     for edge in G.edges():
        #         f.write(f"{edge[0]} {edge[1]}\n")


        save_positions_to_file(positions, iteration, current_dir)


        # Print the initial infected nodes once after the iteration
        print("\nInitial infected nodes in iteration {}:".format(iteration))
        print("Infected nodes:", list(initial_infected_nodes))

        # Calculate R0 for the current iteration
        R0 = calculate_R0(beta=0.2, mu=0.1, G=G, positions=positions, r_threshold=r, sigma=1.0)
        print(f"Basic Reproduction Number R0 for iteration {iteration}: {R0:.2f}")

        position_file = f'positions_iteration_{iteration}.txt'

        beta_critical_from_file = calculate_critical_infection_rate_with_file(mu=0.1, G=G, position_file=position_file, d_threshold=5, sigma=1.0)
        print(f"Critical Infection Rate from file (βcritical) for iteration {iteration}: {beta_critical_from_file:.4f}")

        critical_values.append(beta_critical_from_file)

        # Run SIR model and collect data
        S_over_time = []
        I_over_time = []
        R_over_time = []
        R0_over_time = []


        # Perform a fixed number of SIR updates (e.g., 10 time steps)
        for t in range(10):  # Adjust the number of time steps if needed
            # Calculate distances between nodes
            d_matrix = np.sqrt(np.sum((positions[:, np.newaxis] - positions[np.newaxis, :]) ** 2, axis=2))

            # Update S, I, and R using the SIR model
            dS = np.zeros(N)
            dI = np.zeros(N)
            dR = np.zeros(N)

            for i in range(N):
                # Calculate total influence from infected neighbors within threshold distance
                total_influence = 0
                for j in range(N):
                    if d_matrix[i, j] <= r:
                        total_influence += I[j] * np.exp(- (d_matrix[i, j] ** 2) / (2 * 1.0 ** 2))  # Use sigma = 1.0 or adjust as needed

                dS[i] = dS_dt(S[i], I[i], 0.2, total_influence)  # Use beta = 0.2 or adjust as needed
                dI[i] = dI_dt(S[i], I[i], 0.2, total_influence, 0.1)  # Use mu = 0.1 or adjust as needed
                dR[i] = dR_dt(I[i], 0.1)  # Use mu = 0.1 or adjust as needed

            S += dS
            I += dI
            R += dR

            # Ensure values stay within limits (no negative S, I, or R)
            S = np.clip(S, 0, 1)
            I = np.clip(I, 0, 1)
            R = np.clip(R, 0, 1)

            # Sum up total number of S, I, and R at this time step
            S_total = np.sum(S)
            I_total = np.sum(I)
            R_total = np.sum(R)

            # Store S, I, R over time
            S_over_time.append(S_total)
            I_over_time.append(I_total)
            R_over_time.append(R_total)

            R01 = calculate_R0(beta=0.2, mu=0.1, G=G, positions=positions, r_threshold=r, sigma=sigma)
            R0_over_time.append(R01)

        total_S_over_time_all.extend(S_over_time)
        total_I_over_time_all.extend(I_over_time)
        total_R_over_time_all.extend(R_over_time)
        all_I_over_time.extend(I_over_time)
        all_R0_over_time.extend(R0_over_time)

        max_I_per_iteration.append(np.max(I_over_time))

        # Plot SIR graph for this iteration
        plot_SIR(S_over_time, I_over_time, R_over_time, iteration, start_time=0, filename=f"SIR_iteration_{iteration}.png")

        # Update positions and plot mobility
        plot_mobility(old_positions, positions, moved_nodes, infected_nodes, G, filename=f"mobility_iteration_{iteration}.png")
        
        # beta_critical = calculate_critical_infection_rate(mu=0.1, G=G, positions=positions, d_threshold=5, sigma=1)
        # print(f"Critical Infection Rate (βcritical): {beta_critical:.4f}")
        
        



    # Combine SIR graphs for all iterations
    combine_SIR_graphs(total_S_over_time_all, total_I_over_time_all, total_R_over_time_all, filename="combined_SIR.png")

    plot_combined_infection_over_time(total_I_over_time_all, len(r_values), filename="combined_infection.png")

    # plot_continuous_R0_over_time(all_R0_over_time)

    plot_infection_vs_beta_critical(critical_values, max_I_per_iteration, filename="infection_vs_beta_critical.png")


# Define parameters
N = 9603
velocity = 0.05
trest = 5
tmove = 2
dimensions = [10, 10]
pstat = 0.72
r_values = [ 0.25, 0.50, 0.75, 1.0, 1.25]
nodes_to_move_list = [250,153,1700,1500,1300]
critical_values = []


generate_network(N, velocity, trest, tmove, dimensions, pstat, r_values, nodes_to_move_list)

plot_Bcritical_vs_radius(r_values, critical_values)
