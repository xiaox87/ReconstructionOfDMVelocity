#! /home/xiaoliang/.conda/envs/xiaoliang/bin/python

import sys
import argparse
from typing import List
import numpy as np
from scipy import fftpack
from scipy.integrate import odeint
from scipy.interpolate import interp1d


def Hz(omegam, w, h, z):
    return (
        100
        * h
        * np.sqrt(
            omegam * (1.0 + z) ** 3.0 + (1.0 - omegam) * (1.0 + z) ** (3.0 * (1 + w))
        )
    )
parser = argparse.ArgumentParser(
    prog="py_cic_linear_velocity", usage="To calculate linear velocity field"
)
parser.add_argument("inputfilename", help="The filename of rho field")
parser.add_argument("boxsize", type=float, help="boxsize")
parser.add_argument("Nmesh", type=int, help="The number of mesh per dimention.")
parser.add_argument("redshift", type=float, help="redshift")

parser.add_argument(
    "--omega_m", "-om", type=float, help="Assume wCDM, default 0.3071", default=0.3071
)
parser.add_argument(
    "--w_0", "-w", type=float, help="Assume wCDM, default -1.0", default=-1.0
)
parser.add_argument(
    "--cal_p", "-p", help="If set, will calculate p field", action="store_true"
)

parser.add_argument(
    "--input_format",
    "-format",
    help="Only support binary_c, binary_npy and ascii. Default binary_c",
    default="binary_c",
)
parser.add_argument(
    "--output_filename",
    "-o",
    help="The filename of output, default ${inputfilename}_vx/y/zgrid or ${inputfilename}.px/y/zgrid",
    default=None,
)

if len(sys.argv) == 1:
    parser.print_help()
    exit(0)

argv = parser.parse_args()
filename = argv.inputfilename
boxsize = argv.boxsize
ngrid = argv.Nmesh
z = argv.redshift
om = argv.omega_m
w = argv.w_0
is_cal_p = argv.cal_p

input_format = argv.input_format
output = argv.output_filename

if output is None:
    output = filename


def cal_f(om: float, w: float, z: float) -> float:
    Omega_r = 0.0
    Omega_m = om
    Omega_k = 0.0
    Omega_l = 1 - Omega_m - Omega_r - Omega_k
    w = w
    a_1 = 1.0 / (1 + z)

    def HdH0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w):
        return (
            Omega_r / a**4
            + Omega_m / a**3
            + Omega_k / a**2
            + Omega_l / a ** (3 * (1 + w))
        )

    def dotH_H0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w):
        return (
            -2 * Omega_r / a**4
            - 3.0 / 2.0 * Omega_m / a**3
            - Omega_k / a**2
            - 3.0 / 2.0 * (1.0 + w) * Omega_l / a ** (3 * (1 + w))
        )

    def growth_eq(y, lna):
        nonlocal Omega_r, Omega_m, Omega_k, Omega_l, w
        a = np.exp(lna)
        G, dG = y
        return [
            dG,
            -(
                4.0
                + dotH_H0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w)
                / HdH0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w)
            )
            * dG
            - (
                3.0
                + dotH_H0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w)
                / HdH0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w)
                - 3.0
                / 2.0
                * 1.0
                / HdH0_2(a, Omega_r, Omega_m, Omega_k, Omega_l, w)
                * Omega_m
                / a**3
            )
            * G,
        ]

    # set initial conditions
    a_ini = 1.0e-2  # it can be arbitrary, as long as 3.e-4 << a_ini << 1
    Hsq_ini = HdH0_2(a_ini, Omega_r, Omega_m, Omega_k, Omega_l, w)
    dotH_ini = dotH_H0_2(a_ini, Omega_r, Omega_m, Omega_k, Omega_l, w)
    coef_1 = 4 + dotH_ini / Hsq_ini
    coef_0 = 3 + dotH_ini / Hsq_ini - 1.5 / Hsq_ini / a_ini**3 * Omega_m
    eps = coef_0 / (coef_1 - coef_0 - 1.0)
    G_ini = 1.0 + eps  # this is arbitrary normalization; will renormalize in the end
    dGdN_ini = -eps

    nsteps = 500
    lna = np.linspace(np.log(a_ini), 0.0, nsteps)
    a = np.exp(lna)
    Dbya = odeint(growth_eq, [G_ini, dGdN_ini], lna)
    # now renormalize to D(z=0) = 1
    # D = Dbya[:, 0] / Dbya[nsteps - 1, 0] * a
    # compute the growth rate f = d ln D/d ln a
    f = 1.0 + Dbya[:, 1] / Dbya[:, 0]

    # interpolate to get functions D(a), f(a)
    # Dofa = interp1d(a, D, kind="cubic")
    fofa = interp1d(a, f, kind="cubic")
    return fofa(a_1)


# def rho_to_v(rho: np.ndarray, boxsize: float, a_f_H:List):
#     a, f, H = a_f_H
#     rho_mean = np.mean(rho)
#     delta_rho = rho / rho_mean
#     delta_rho_k = fftpack.fftn(delta_rho)
#     n = rho.shape[0]
#     k_1d = fftpack.fftfreq(n, d=boxsize / (2 * np.pi * n))  # 1/dn = 2pi/L
#     k_vector = np.meshgrid(k_1d, k_1d, k_1d)

#     k_norm = np.clip(np.linalg.norm(k_vector, axis=0), 1e-15, None, None)
#     v_k = 1j * a * f * H * delta_rho_k * k_vector / k_norm**2
#     v = np.empty((3,n,n,n))
#     for i in range(3):
#         v[i] = np.real(fftpack.ifftn(v_k[i]))

#     return v
def rho_to_v(rho,boxsize,a_f_H):
    a,f,H = a_f_H
    rho_mean = np.mean(rho)
    delta = (rho - rho_mean) / rho_mean
    delta_k = fftpack.fftn(delta)
    n = np.shape(delta_k)[0]
    k_vector = np.empty((3,n,n,n),dtype=float)
    k_1d = fftpack.fftfreq(n,d=boxsize/(2*np.pi*n))
    k_vector= np.meshgrid(k_1d, k_1d, k_1d, indexing="ij")

    k_norm = np.clip(np.linalg.norm(k_vector,axis=0),1e-10,None,None)
    v_x = np.empty((3,) + k_norm.shape,dtype=float)
    for i in range(3):
        v_x[i] = np.real(fftpack.ifftn(1j*k_vector[i]/k_norm**2 * a*H*f*delta_k))
    return v_x


print(f"Now read data from {filename}")
if input_format == "binary_c":
    rho_mesh = np.fromfile(filename, dtype=np.float64).reshape(ngrid, ngrid, ngrid)
elif input_format == "binary_npy":
    rho_mesh = np.load(filename)
else:
    raise ValueError("Only support binary_c and binary_npy now.")

h = 0.7  # arbitary
f = cal_f(om, w, z)
H = Hz(om, w, h, z) / h
a = 1.0 / (1.0 + z)

if is_cal_p:
    print("Now calculate p field.")
else:
    print("Now calculate v field.")
v_mesh = rho_to_v(rho_mesh, boxsize, [a, f, H])
if is_cal_p:
    result = v_mesh * rho_mesh
else:
    result = v_mesh

vp_char = "p" if is_cal_p else "v"
output_strs = [
    output.replace('.npy','') + f"_{vp_char}{xyz_char}grid{ngrid:d}.npy" for xyz_char in ["x", "y", "z"]
]

for i, output in enumerate(output_strs):
    print('output_strs: ',output_strs)
    np.save(output, result[i])
    print(f"{output} save done.")
