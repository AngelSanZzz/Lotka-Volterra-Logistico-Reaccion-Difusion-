import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# UNIDADES Y PARÁMETROS NUMÉRICOS
# Longitud: milímetros (mm)
# Tiempo: horas (h)
# Densidad: individuos / mm²
Nx, Ny = 60, 60            # Tamaño de la malla
L_x, L_y = 60.0, 60.0       # Tamaño físico del dominio (60.0 mm x 60.0 mm)}
dx = L_x / (Nx - 1)        # Diferencial espacial
dt = 0.005                 # Diferencial temporal
steps = 10000              # Iteraciones totales
snapshot_interval = 20    

# PARÁMETROS FÍSICOS
alpha = -0.2     # Crecimiento de presas (1/h)
beta  = 3.0     # Tasa de depredación (mm² / (individuos * h))
delta = 0.5     # Tasa de conversión de alimento (mm² / (individuos * h))
gamma = 0.5     # Tasa de mortalidad (1/h)
Du    = 0.002   # Coeficiente de difusión de presas (mm²/h)
Dv    = 0.01    # Coeficiente de difusión de depredadores (mm²/h)
K     = 5.5    # Capacidad de carga del medio (individuos / mm²)

# CONDICIONES INICIALES
u0 = np.zeros((Nx, Ny))
v0 = np.zeros((Nx, Ny))
num_colonies = 30
sigma_mm = 3    # Tamaño físico de la colonia en mm
sigma = sigma_mm / dx # Convertido a nodos
u_peak = 4.0      # Densidad máxima inicial de presas
v_peak = 3.0      # Densidad máxima inicial de depredadores

x = np.linspace(0, L_x, Nx)
y = np.linspace(0, L_y, Ny)
X, Y = np.meshgrid(x, y, indexing='ij')

# Posicionamiento aleatorio de colonias microscópicas
for _ in range(num_colonies):
    cx = np.random.uniform(0, L_x)
    cy = np.random.uniform(0, L_y)
    gauss = np.exp(-((X-cx)**2 + (Y-cy)**2)/(2*sigma_mm**2))
    if np.random.rand() > 0.5:
        u0 += u_peak * gauss
    else:
        v0 += v_peak * gauss

u0 += 0.2
v0 += 0.1

# OPERADORES
def laplacian(Z):
    Z_ext = Z.copy()
    # Condiciones de frontera de flujo cero
    Z_ext[0,:]  = Z_ext[1,:]
    Z_ext[-1,:] = Z_ext[-2,:]
    Z_ext[:,0]  = Z_ext[:,1]
    Z_ext[:,-1] = Z_ext[:,-2]   
    # Laplaciano discreto de 5 puntos
    return (
        np.roll(Z_ext,1,0) + np.roll(Z_ext,-1,0) +
        np.roll(Z_ext,1,1) + np.roll(Z_ext,-1,1) -
        4*Z_ext
    ) / dx**2

def reaction(u, v):
    du = alpha*u*(1 - u/K) - beta*u*v
    dv = delta*u*v - gamma*v
    return du, dv

def step_euler(u, v):
    du, dv = reaction(u, v)
    u_new = u + dt*(du + Du*laplacian(u))
    v_new = v + dt*(dv + Dv*laplacian(v))
    return np.maximum(u_new, 0), np.maximum(v_new, 0)

def step_imex(u, v):
    du, dv = reaction(u, v)
    u_star = u + dt*du
    v_star = v + dt*dv
    u_new, v_new = u_star.copy(), v_star.copy()

    # Solución implícita para el término difusivo
    for _ in range(15):
        u_new = u_star + dt*Du*laplacian(u_new)
        v_new = v_star + dt*Dv*laplacian(v_new)
    return np.maximum(u_new, 0), np.maximum(v_new, 0)

# EJECUCIÓN DE LA SIMULACIÓN
u_e, v_e = u0.copy(), v0.copy()
u_i, v_i = u0.copy(), v0.copy()

snap_e_u, snap_e_v = [], []
snap_i_u, snap_i_v = [], []
snap_time = []
time = []
pop_e_u, pop_e_v = [], []
pop_i_u, pop_i_v = [], []

dA = dx * dx
for step in range(steps):
    current_t = step * dt
    u_e, v_e = step_euler(u_e, v_e)
    u_i, v_i = step_imex(u_i, v_i)

    # Población total estimada
    pop_e_u.append(np.sum(u_e) * dA)
    pop_e_v.append(np.sum(v_e) * dA)
    pop_i_u.append(np.sum(u_i) * dA)
    pop_i_v.append(np.sum(v_i) * dA)
    time.append(current_t)

    if step % snapshot_interval == 0:
        snap_e_u.append(u_e.copy())
        snap_e_v.append(v_e.copy())
        snap_i_u.append(u_i.copy())
        snap_i_v.append(v_i.copy())
        snap_time.append(current_t)

# VISUALIZACIÓN ANIMADA
vmin_u, vmax_u = 0, 6.0
vmin_v, vmax_v = 0, 4.0
plt.ion()

fig, axs = plt.subplots(2, 2, figsize=(11, 9))
extent = [0, L_x, 0, L_y]

im_e_u = axs[0,0].imshow(snap_e_u[0], cmap='viridis', vmin=vmin_u, vmax=vmax_u, extent=extent)
axs[0,0].set_title("Euler - Presas (u)")
axs[0,0].set_ylabel("y (mm)")

im_e_v = axs[1,0].imshow(snap_e_v[0], cmap='inferno', vmin=vmin_v, vmax=vmax_v, extent=extent)
axs[1,0].set_title("Euler - Depredadores (v)")
axs[1,0].set_xlabel("x (mm)")
axs[1,0].set_ylabel("y (mm)")

im_i_u = axs[0,1].imshow(snap_i_u[0], cmap='viridis', vmin=vmin_u, vmax=vmax_u, extent=extent)
axs[0,1].set_title("IMEX - Presas (u)")

im_i_v = axs[1,1].imshow(snap_i_v[0], cmap='inferno', vmin=vmin_v, vmax=vmax_v, extent=extent)
axs[1,1].set_title("IMEX - Depredadores (v)")
axs[1,1].set_xlabel("x (mm)")

fig.colorbar(im_e_u, ax=axs[0,:], fraction=0.03, label="Densidad (ind/mm²)")
fig.colorbar(im_e_v, ax=axs[1,:], fraction=0.03, label="Densidad (ind/mm²)")

for i in range(len(snap_e_u)):
    im_e_u.set_data(snap_e_u[i])
    im_e_v.set_data(snap_e_v[i])
    im_i_u.set_data(snap_i_u[i])
    im_i_v.set_data(snap_i_v[i])
    plt.suptitle(f"Tiempo de simulación: {snap_time[i]:.2f} horas")
    plt.pause(0.01)
plt.ioff()
plt.show()

# GRÁFICAS DE POBLACIÓN

# Gráfica de Presas
plt.figure()
plt.plot(time, pop_e_u, label="Euler")
plt.plot(time, pop_i_u, '--', label="IMEX")
plt.title("Población Absoluta de Presas en el Dominio")
plt.xlabel("Tiempo (horas)")
plt.ylabel("Población Total (individuos)")
plt.legend()
plt.grid(True)
plt.show()

# Gráfica de Depredadores
plt.figure()
plt.plot(time, pop_e_v, label="Euler")
plt.plot(time, pop_i_v, '--', label="IMEX")
plt.title("Población Absoluta de Depredadores en el Dominio")
plt.xlabel("Tiempo (horas)")
plt.ylabel("Población Total (individuos)")
plt.legend()
plt.grid(True)
plt.show()


#ESPACIO DE FASES
u_star = gamma / delta
v_star = (alpha/beta) * (1 - u_star/K)
print("Equilibrio teórico:")
print(f"u* = {u_star:.3f} ind/mm²")
print(f"v* = {v_star:.3f} ind/mm²")
# Promedios espaciales
u_mean = [np.mean(s) for s in snap_i_u]
v_mean = [np.mean(s) for s in snap_i_v]
# Espacio de fase 3D
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(u_mean, v_mean, snap_time, color='green', label='Trayectoria media')
ax.scatter(u_star, v_star, 0, color='red', s=100, label='Equilibrio Teórico')
ax.set_xlabel("Presas u (ind/mm²)")
ax.set_ylabel("Depredadores v (ind/mm²)")
ax.set_zlabel("Tiempo (horas)")
ax.set_title("Espacio de fase 3D temporal")
ax.legend()
plt.show()
# Campo de fase 2D
u_vals = np.linspace(0, 6, 20)
v_vals = np.linspace(0, 4, 20)
U, V = np.meshgrid(u_vals, v_vals)
du, dv = reaction(U, V)
plt.figure()
plt.streamplot(U, V, du, dv, color='gray', density=0.8)
plt.plot(u_mean, v_mean, 'g', linewidth=2, label='Trayectoria Promedio IMEX')
plt.scatter(u_star, v_star, color='red', zorder=5, s=50, label='Equilibrio Teórico')
plt.xlabel("Densidad de Presas u (ind/mm²)")
plt.ylabel("Densidad de Depredadores v (ind/mm²)")
plt.title("Espacio de Fase Local vs. Trayectoria Promedio")
plt.legend()
plt.grid(True)
plt.show()