import numpy as np

## Dynamics EOM:
G = 6.674e-11
AU = 1.496e11
days = 86400
G_AU = G * (1/AU)**3 * days**2 # AU^3 kg^-1 day^-2
def accel(r, mass):
    N = len(mass)
    a = np.zeros_like(r)
    for i in range(N):
        for j in range(N):
            if i != j:
                diff = r[j] - r[i]
                dist = np.linalg.norm(diff)
                a[i] += G_AU * mass[j] * diff / dist**3
    
    return a


def simulate(r0, v0, masses, dt, tstep, method):
    r = r0.copy()
    v = v0.copy()
    
    trajectory = np.zeros((tstep, len(masses), 3))
    energy = np.zeros(tstep)
    
    for i in range(tstep):
        r, v = method(r, v, masses, dt, accel)
        trajectory[i] = r
        energy[i] = total_energy(r, v, masses)
    
    return trajectory, energy

def total_energy(r, v, masses):
    AU = 1.496e11
    day = 86400
    v_si = v * AU / day
    
    KE = 0.5 * np.sum(masses[:, None] * v_si**2)
    
    PE = 0
    N = len(masses)
    for i in range(N):
        for j in range(i+1, N):
            dist_m = np.linalg.norm(r[j] - r[i]) * AU
            PE -= 6.674e-11 * masses[i] * masses[j] / dist_m
    
    return KE + PE



