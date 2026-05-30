import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.integrate import odeint

np.random.seed(42)


N = 4000
AREA_SIZE = 200
beta = 0.05
mu = 0.02
dT = 3.0
sigma = 1.5
velocity = 1.0
T = 500
dt = 1.0
initial_infected_fraction = 0.01




def move_nodes(pos, velocity, area):
    theta = np.random.uniform(0, 2*np.pi, len(pos))
    pos[:,0] = (pos[:,0] + velocity*np.cos(theta)) % area
    pos[:,1] = (pos[:,1] + velocity*np.sin(theta)) % area
    return pos


def build_network(pos, dT, sigma):
    D = cdist(pos, pos)
    A = np.zeros_like(D)
    mask = D <= dT
    A[mask] = np.exp(-(D[mask]**2)/(2*sigma**2))
    np.fill_diagonal(A, 0)
    return A

positions = np.random.uniform(0, AREA_SIZE, (N,2))

S = np.ones(N)
I = np.zeros(N)
R = np.zeros(N)

infected = np.random.choice(
    N, int(initial_infected_fraction*N), replace=False
)
I[infected] = 1
S[infected] = 0

S_hist, I_hist, R_hist = [], [], []
spread_speed = []

for t in range(T):
    positions = move_nodes(positions, velocity, AREA_SIZE)
    A = build_network(positions, dT, sigma)

    infection_force = A @ I

    dS = -beta*S*infection_force
    dI = beta*S*infection_force - mu*I
    dR = mu*I

    S += dS*dt
    I += dI*dt
    R += dR*dt

    S = np.clip(S,0,1)
    I = np.clip(I,0,1)
    R = np.clip(R,0,1)

    S_hist.append(S.sum())
    I_hist.append(I.sum())
    R_hist.append(R.sum())
    spread_speed.append(np.mean(dI)/(AREA_SIZE**2))


rho = N/(AREA_SIZE**2)

R0 = (beta/mu)*np.pi*rho*sigma**2*(1-np.exp(-(dT**2)/(sigma**2)))
beta_critical = mu/(np.pi*rho*sigma**2*(1-np.exp(-(dT**2)/(sigma**2))))
epidemic_size = np.sum(I_hist)

print("R0 =", R0)
print("beta_critical =", beta_critical)
print("Epidemic size =", epidemic_size)

print("Figure1")
plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
ax.plot(S_hist,label="Susceptible")
ax.plot(I_hist,label="Infected")
ax.plot(R_hist,label="Recovered")
ax.legend()
ax.set_title("GNMN-SIR Dynamics")
ax.set_xlabel("Time Step")
ax.set_ylabel("Number of Individuals")
plt.savefig("fig1_gnmn_sir.png", dpi=300)

print("Figure2")
def classical(y,t,b,m):
    S,I,R = y
    return [-b*S*I, b*S*I-m*I, m*I]

sol = odeint(classical,[0.99,0.01,0],np.arange(T),args=(beta,mu))

plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
ax.plot(sol[:,1],label="Classical SIR")
ax.plot(np.array(I_hist)/N,'--',label="GNMN-SIR")
ax.legend()
ax.set_title("GNMN-SIR vs Classical SIR")
ax.set_xlabel("Time Step")
ax.set_ylabel("Fraction of Infected Individuals")
plt.savefig("fig2_comparison.png", dpi=300)

print("Figure3")
dT_values=np.linspace(0.1,10,100)
k_eff=np.pi*rho*sigma**2*(1-np.exp(-(dT_values**2)/(sigma**2)))
plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
ax.plot(dT_values,k_eff)
ax.set_title("Effective Degree vs dT")
ax.set_xlabel("dT")
ax.set_ylabel("k_eff")
plt.savefig("fig3_keff.png", dpi=300)

print("Figure4")
beta_c=[]
for x in dT_values:
    beta_c.append(mu/(np.pi*rho*sigma**2*(1-np.exp(-(x**2)/(sigma**2)))))
plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
ax.plot(dT_values,beta_c)
ax.set_title("Critical Infection Rate vs dT")
ax.set_xlabel("dT")
ax.set_ylabel("Critical Beta")
plt.savefig("fig4_beta_critical.png", dpi=300)

print("Figure5")
sigmas=[0.5,1,2,3,5]
plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
for s_val in sigmas:
    vals=(beta/mu)*np.pi*rho*s_val**2*(1-np.exp(-(dT_values**2)/(s_val**2)))
    ax.plot(dT_values,vals,label=f"sigma={s_val}")
ax.legend()
ax.set_title("R0 vs dT")
ax.set_xlabel("dT")
ax.set_ylabel("R0")
plt.savefig("fig5_R0_vs_dT.png", dpi=300)

print("Figure6")
sigma_range=np.linspace(0.1,6,100)
plt.figure(figsize=(8,5))
ax = plt.gca() # Get current axes
for d_val in [1,2,4,6,8]:
    vals=(beta/mu)*np.pi*rho*sigma_range**2*(1-np.exp(-(d_val**2)/(sigma_range**2)))
    ax.plot(sigma_range,vals,label=f"dT={d_val}")
ax.legend()
ax.set_title("R0 vs sigma")
ax.set_xlabel("sigma")
ax.set_ylabel("R0")
plt.savefig("fig6_R0_vs_sigma.png", dpi=300)




