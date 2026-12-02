import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#q = -1.602e-19
#m = 9.11e-31
q = 1.602e-19
m = 1.673e-27
pos0 = np.array([0,0,0])
v0 = np.array([0,0,0])
E = np.array([0,-1,0])
B = np.array([0,0,1])

cyc_freq = abs(q)*np.linalg.norm(B)/m
loop_time = 2 * np.pi / cyc_freq
t_end = loop_time * 5

def lorentz(time, state):
    a = (q/m)*(E + np.cross(state[3:6],B))
    return np.concatenate([state[3:6], a])


solve = solve_ivp(lorentz, (0,t_end), np.concatenate([pos0,v0]), rtol=1e-9, t_eval=np.linspace(0,t_end,2000))

ax = plt.figure().add_subplot(projection='3d')
ax.plot(solve.y[0],solve.y[1], solve.y[2])
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")
ax.set_title(f"q = {q} C, m = {m} kg \n E = {E} V/m, B = {B} T \n v0 = {v0} m/s, t = 0 to {t_end:.3e} s")
#plt.savefig("electron.png")
plt.savefig("proton.png")
