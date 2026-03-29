import numpy as np

## RK4 Numerical Solver for position and velocity:
def rk4(r, v, mass, dt, accel):
    """
    r : N x 3 array of position (x,y,z components)
    v : N x 3 array of velocity (x,y,z components)
    masses : N x 1 array of masses
    dt : timestep
    """
    k1v = accel(r, mass) ## Derivative of v is acceleration
    k1r = v              ## Derivative of r is velocity

    k2v = accel(r + 0.5*k1r*dt, mass)
    k2r = v + 0.5*k1v*dt

    k3v = accel(r + 0.5*k2r*dt, mass)
    k3r = v + 0.5*k2v*dt

    k4v = accel(r + k3r*dt, mass)
    k4r = v + k3v*dt

    r_step = r + (dt/6)*(k1r + 2*k2r + 2*k3r + k4r)
    v_step = v + (dt/6)*(k1v + 2*k2v + 2*k3v + k4v)

    return r_step, v_step


def yoshida(r, v, masses, dt, accel):
    cbrt2 = 2**(1/3)
    w0 = -cbrt2 / (2 - cbrt2)
    w1 = 1 / (2 - cbrt2)

    c = [w1/2, (w0 + w1)/2, (w0 + w1)/2, w1/2]
    d = [w1, w0, w1]

    Q1 = r + c[0] * v * dt
    P1 = v + d[0] * accel(Q1, masses) * dt

    Q2 = Q1 + c[1] * P1 * dt
    P2 = P1 + d[1] * accel(Q2, masses) * dt

    Q3 = Q2 + c[2] * P2 * dt
    P3 = P2 + d[2] * accel(Q3, masses) * dt

    r_step = Q3 + c[3] * P3 * dt
    v_step = P3

    return r_step, v_step