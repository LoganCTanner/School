#!/usr/bin/env python
# coding: utf-8

# In[124]:


import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

np.set_printoptions(formatter={'float_kind': lambda x: f"{x:.3g}"})


# In[81]:


class Specie:
    def __init__(self, name, q, m):
        self.name = name
        self.q = q
        self.m = m


# In[82]:


fundamental_charge = 1.602*10**(-19)


# In[83]:


electron = Specie("electron", -fundamental_charge, 9.11*10**(-31))
proton = Specie("proton", fundamental_charge, 1.673*10**(-27))


# In[84]:


species = [electron, proton]


# In[85]:


# State [posX0, posY0, posZ0, velX0, velY0, velZ0, Ex0, Ey0, Ez0, Bx0, By0, Bz0]
def lorentz(time, state, species, fields):
    a = (species.q/species.m)*(fields.E_func(time, state[0:3], species) + np.cross(state[3:6],fields.B_func(time, state[0:3],species)))
    return np.concatenate([state[3:6], a])


# In[86]:


def cyc_freq(q,B,m):
    return abs(q)*np.linalg.norm(B)/m


# In[87]:


def t_interval(q, B, m):
    c_f = cyc_freq(q,B,m)
    loop_time = 2 * np.pi / c_f
    t_end = loop_time * 5
    return [0,t_end]


# In[88]:


def larmor_radius(m, v_perp, q, B):
    return (m*v_perp)/(abs(q)*B)


# In[89]:


class FieldConfig:
    def __init__(self, name, B_func, E_func):
        self.name = name
        self.B_func = B_func
        self.E_func = E_func


# In[90]:


grad = 1000
def B_gradB(t, pos,species):
    return np.array([0, 0, 1 + grad*pos[1]])
def E_gradB(t,pos,species):
    return np.array([0,0,0])

gradB_field = FieldConfig("gradB", B_gradB, E_gradB)


# In[91]:


def B_ExB(t,pos,species):
    return np.array([0,0,1])
def E_ExB(t,pos,species):
    return np.array([0,1,0])
ExB_field = FieldConfig("ExB", B_ExB, E_ExB)


# In[92]:


def B_Polarization(t,pos, species):
    return np.array([0,0,1])
def E_Polarization(t, pos, species):
    c_f = cyc_freq(species.q, B_Polarization(t,pos,species), species.m)
    return np.array([0,1 + 0.1*c_f*t,0])
Polarization_field = FieldConfig("Polarization", B_Polarization, E_Polarization)


# In[114]:


def B_Party(t,pos,species):
    return np.array([0,6,9])
def E_Party(t,pos,species):
    return np.array([4,2,0])
Party_field = FieldConfig("Party", B_Party, E_Party)


# In[120]:


fields = [gradB_field, ExB_field, Polarization_field, Party_field]


# In[129]:


def fmt(a):
    return np.array2string(np.asarray(a), formatter={'float_kind': lambda x: f"{x:.3g}"})

def make_plot(s,q,m,E,B,v0,t_end, specie, field):
    ax = plt.figure().add_subplot(projection='3d')
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{specie.name}, {field.name}\nq = {q:.4g} C, m = {m:.4g} kg\nE0 = {fmt(E)} V/m, B0 = {fmt(B)} T\nv0 = {fmt(v0)} m/s, t = 0 to {t_end:.3e} s")
    ax.plot(s.y[0], s.y[1], s.y[2])
    ax.ticklabel_format(style='sci', scilimits=(0, 0), axis='both')


# In[122]:


def run(s, fields, pos0, v0):
    B0 = fields.B_func(0, pos0, s)
    t_end = t_interval(s.q, B0, s.m)[1]
    solve = solve_ivp(lorentz, (0,t_end), np.concatenate([pos0,v0]), rtol=1e-9, t_eval=np.linspace(0,t_end,2000), args=(s,fields))
    make_plot(solve, s.q, s.m, fields.E_func(0,pos0, s), fields.B_func(0, pos0, s), v0, t_end, s, fields)



# In[116]:


pos0 = np.array([0,0,0])

v0_stationary = np.array([0,0,0])

gB = gradB_field.B_func(0,pos0,electron)
L = np.linalg.norm(gB) / grad
loops = 5
eps = 1 / (np.pi * loops)
v_perp_e = eps * cyc_freq(electron.q, np.linalg.norm(gB), electron.m) * L
v_perp_p = eps * cyc_freq(proton.q, np.linalg.norm(gB), proton.m) * L
v0_moving_e = np.array([v_perp_e,0,0])
v0_moving_p = np.array([v_perp_p,0,0])

v0_Party = np.array([.800,8,5])


# In[134]:


for i in fields:
    for j in species:   
        if i.name == "gradB":
            v = v0_stationary
            run(j,i,pos0,v)
            v = v0_moving_e if j.name == "electron" else v0_moving_p
            run(j,i,pos0,v)
        elif i.name == "Party":
            v = v0_Party
            run(j,i,pos0,v)
        else:
            v = v0_stationary
            run(j, i, pos0, v)

