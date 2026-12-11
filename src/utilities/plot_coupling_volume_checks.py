"""
Mass conservation checks of a coupled 1D-0D run (section 9 of the design document of the mass-conservative coupling),
from the volume diagnostics that the two solvers write at the output times, all in m3:
- coupling_volumes.txt, written by the 1D solver in its results folder (res/): t, V_1D, received_k, M_k, open_j, junctions;
- sol0D_coupling.txt, written by the 0D solver (main0d) in the folder it runs in: t, V_0D, M_k.

The volumes received_k, M_k, open_j and junctions are accumulated since the start of the run, which is before the first
output time when the outputs start after pre_time. Checks 1 and 2 are these values as written; checks 3 and 4 are changes
since the first output time, where V_0D and V_1D are first known.
1. 1D-0D interfaces: received_k - M_k, the volume the 1D vessels received at connection k minus the volume M_k that the
   0D model sent through it. Round-off.
2. 1D network: junctions = V_1D - V_1D(0) - sum_k M_k - sum_j open_j, the residual of the 1D volume balance: the volume
   gained at the 1D-1D junctions, whose boundary method is not exactly conservative (the 1D-1D junction leak), plus
   round-off (check 1 summed over the connections, and the conservation error of the finite-volume update). Round-off
   only for a 1D network without 1D-1D junctions: a node where 1D vessels meet a 0D module is a 1D-0D connection, whose
   conservation is check 1.
3. 0D: change of V_0D + sum_k M_k. Round-off for a closed-loop 0D model. For an open 0D model, it is the volume that
   entered through its boundary modules (inflow, terminals to a fixed venous pressure, ...), which is not accumulated.
4. Total: change of the total volume V_0D + V_1D, and its parts: the volume that entered through the open 1D boundaries
   (sum_j open_j), through the 0D boundary modules (check 3) and in the 1D network (check 2). For a closed-loop 0D model
   without open 1D boundaries, the total changes by the residual of check 2 only. The parts add up to the change of the
   total by construction, so their residual (printed) only checks that the two files agree (M_k, output times); the
   conservation itself is checked by checks 1-3.

Usage:
    python plot_coupling_volume_checks.py <coupling_volumes.txt, or its folder> [<sol0D_coupling.txt, or its folder>]
                                          [--T0 <cardiac period>] [--out <figure file>] [--show]
Without the 0D file, only checks 1 and 2 are done. The figure is saved next to coupling_volumes.txt by default.
With --T0 (the parameter T of the model, in s), the changes over each complete cycle from the first output time are also
printed, to see how close the run is to a periodic state: there, V_0D, V_1D and the total come back to the same values
every cycle, while the volumes through the open 1D boundaries and through the 0D boundary modules are cumulative, and
change every cycle by the same amounts, of opposite signs (net inflow and net outflow per cycle).
"""
import argparse
import os
import sys

import numpy as np

NAME = 'plot_coupling_volume_checks'


def read_volume_file(path, file_name):
    """Read a volume diagnostics file: its column names (first header line, '# 0: name; 1: name; ...') and its data."""
    if os.path.isdir(path):
        path = os.path.join(path, file_name)
    if not os.path.isfile(path):
        sys.exit(f"{NAME} :: ERROR: {path} not found")
    with open(path) as f:
        header = f.readline().strip().lstrip('#').strip().rstrip(';')
    names = [column.split(': ', 1)[1] for column in header.split('; ')]
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] != len(names):
        sys.exit(f"{NAME} :: ERROR: {path} has {data.shape[1]} columns, but its header names {len(names)}")
    return path, names, data


def columns(names, prefix):
    """Indices of the columns whose name starts with prefix (e.g. 'M_' for M_1[m3], M_2[m3], ...)."""
    return [i for i, name in enumerate(names) if name.startswith(prefix)]


def print_cycles(T0, t, series, volumes, M):
    """Print the changes over each complete cycle [t_0 + n T0, t_0 + (n+1) T0], t_0 the first output time, taken at the
    nearest output times.
    series: list of (name, values at the times t) to print; volumes: list of (name, values) of the volumes (V_0D, V_1D)
    whose drift is printed;
    M: the M_k at the times t (one column per connection), for the scale of the drift, sum_k |change of M_k| (the volume
    exchanged through the 1D-0D connections in the cycle)."""
    if T0 <= 0.:
        sys.exit(f"{NAME} :: ERROR: --T0 must be positive, not {T0}")
    nCycles = int(np.floor((t[-1] - t[0])/T0 + 1e-6))
    if nCycles < 1:
        print(f"per cycle: no complete cycle of T0 = {T0} s between the first and the last output times ({t[0]}, {t[-1]} s)")
        return
    ends = t[0] + T0*np.arange(nCycles + 1)
    idx = [int(np.argmin(np.abs(t - end))) for end in ends]
    gap = np.max(np.abs(t[idx] - ends))
    print(f"per cycle of T0 = {T0} s from the first output time, changes in m3"
          + (f" (cycle ends at the nearest output times, up to {gap:.3g} s away)" if gap > 1e-9 else "") + ":")
    names = [name for name, _ in series] + ['sum|dM_k|', 'drift']
    print(f"  {'cycle [s]':>17}" + "".join(f"{name:>12}" for name in names))
    for a, b in zip(idx[:-1], idx[1:]):
        changes = [values[b] - values[a] for _, values in series]
        scale = np.sum(np.abs(M[b] - M[a]))
        drift = max(abs(v[b] - v[a]) for _, v in volumes)/scale if scale > 0. else np.nan
        print(f"  {f'{t[a]:.3f}-{t[b]:.3f}':>17}" + "".join(f"{x:12.3e}" for x in changes) + f"{scale:12.3e}{drift:12.3e}")
    print("  (1D open: sum_j open_j; 0D bound.: check 3; 1D resid.: check 2, 1D volume balance residual;\n"
          "   sum|dM_k|: volume exchanged through the 1D-0D connections in the cycle, sum_k |change of M_k|;\n"
          "   drift: largest |change| of " + " and ".join(name for name, _ in volumes)
          + " over sum|dM_k|, which goes to 0 as the run becomes periodic)")


def main():
    parser = argparse.ArgumentParser(description="Mass conservation checks of a coupled 1D-0D run")
    parser.add_argument('vol1d', help="coupling_volumes.txt of the 1D solver, or the folder that contains it")
    parser.add_argument('vol0d', nargs='?', default=None,
                        help="sol0D_coupling.txt of the 0D solver, or the folder that contains it (optional)")
    parser.add_argument('--T0', type=float, default=None,
                        help="cardiac period [s] (parameter T of the model): also print the changes over each cycle")
    parser.add_argument('--out', default=None, help="figure file (default: coupling_volume_checks.png next to the 1D file)")
    parser.add_argument('--show', action='store_true', help="also show the figure")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1D file: checks 1 and 2
    path1d, names1d, d1 = read_volume_file(args.vol1d, 'coupling_volumes.txt')
    recv, M1d, opn = columns(names1d, 'received_'), columns(names1d, 'M_'), columns(names1d, 'open_')
    jun = columns(names1d, 'junctions')[0]
    t1, V1D, junctions = d1[:, 0], d1[:, 1], d1[:, jun]
    if len(recv) != len(M1d):
        sys.exit(f"{NAME} :: ERROR: {path1d}: {len(recv)} 'received' columns, but {len(M1d)} 'M' columns")
    check1 = d1[:, recv] - d1[:, M1d]
    sumOpen = d1[:, opn].sum(axis=1)
    scaleM = np.max(np.abs(d1[:, M1d])) if M1d else 0.
    print(f"1D file: {path1d}\n  {len(M1d)} 1D-0D connections, {len(opn)} open 1D boundaries, {len(t1)} output times")
    print(f"check 1, 1D-0D interfaces, max |received_k - M_k|: {np.max(np.abs(check1), initial=0.):.3e} m3 "
          f"(largest |M_k| {scaleM:.3e} m3)")
    print(f"check 2, 1D volume balance residual (1D-1D junction leak + round-off), max |junctions|: "
          f"{np.max(np.abs(junctions)):.3e} m3 "
          f"(V_1D at the first output time {V1D[0]:.3e} m3)")
    # per-cycle changes (--T0), from the 1D file only (replaced below if the 0D file is given)
    cycles = (t1, [('V_1D', V1D)] + ([('1D open', sumOpen)] if opn else []) + [('1D resid.', junctions)],
              [('V_1D', V1D)], d1[:, M1d])

    # 0D file: checks 3 and 4, at the output times of both files
    have0d = args.vol0d is not None
    if have0d:
        path0d, names0d, d0 = read_volume_file(args.vol0d, 'sol0D_coupling.txt')
        M0d = columns(names0d, 'M_')
        if len(M0d) != len(M1d):
            sys.exit(f"{NAME} :: ERROR: {len(M0d)} connections in {path0d}, but {len(M1d)} in {path1d}: not the same run?")
        t, i0, i1 = np.intersect1d(np.round(d0[:, 0], 9), np.round(t1, 9), return_indices=True)
        if len(t) == 0:
            sys.exit(f"{NAME} :: ERROR: no output time in common between {path0d} and {path1d}")
        print(f"0D file: {path0d}\n  {len(t)} output times in common with the 1D file")
        d0, d1c = d0[i0], d1[i1]
        V0D = d0[:, 1]
        # the M_k of the two files are the same values (the 1D receives them from the 0D)
        print(f"  max |M_k(0D file) - M_k(1D file)|: {np.max(np.abs(d0[:, M0d] - d1c[:, M1d]), initial=0.):.3e} m3")
        check3 = V0D + d0[:, M0d].sum(axis=1)
        check3 -= check3[0]
        # check 4: change of the total volume and its parts, since the first output time (the open_j and the residual of
        # the 1D volume balance are accumulated since the start of the run)
        total = V0D + d1c[:, 1]
        dTotal = total - total[0]
        sumOpenC = d1c[:, opn].sum(axis=1)
        dOpen = sumOpenC - sumOpenC[0]
        dResid1D = d1c[:, jun] - d1c[0, jun]
        residual = dTotal - dOpen - check3 - dResid1D
        print(f"check 3, 0D, max |V_0D + sum_k M_k - initial|: {np.max(np.abs(check3)):.3e} m3 "
              f"(V_0D at the first output time {V0D[0]:.3e} m3; round-off for a closed-loop 0D model only)")
        print(f"check 4, total, change of V_0D + V_1D at the last output time: {dTotal[-1]:.3e} m3 (total at the first "
              f"output time {total[0]:.3e} m3)\n"
              f"  = 1D open boundaries {dOpen[-1]:.3e} + 0D boundary modules (check 3) {check3[-1]:.3e} "
              f"+ 1D volume balance residual (check 2) {dResid1D[-1]:.3e} m3")
        print(f"  max |residual of this split| over the output times: {np.max(np.abs(residual)):.3e} m3 (round-off if the "
              f"two files agree)")
        V1Dc = d1c[:, 1]
        cycles = (t, [('V_0D', V0D), ('V_1D', V1Dc), ('total', total)] + ([('1D open', sumOpenC)] if opn else [])
                  + [('0D bound.', check3), ('1D resid.', d1c[:, jun])], [('V_0D', V0D), ('V_1D', V1Dc)], d1c[:, M1d])

    if args.T0 is not None:
        print_cycles(args.T0, *cycles)

    # figure
    fig, axs = plt.subplots(2, 2 if have0d else 1, sharex=True, squeeze=False, figsize=(12 if have0d else 7, 7))
    ax = axs[0, 0]
    for j, k in enumerate(recv):
        ax.plot(t1, check1[:, j], label=names1d[k].split('[')[0].replace('received_', 'connection '))
    if 0 < len(recv) <= 10:
        ax.legend(fontsize='small')
    ax.set_title('1. 1D-0D interfaces: received$_k$ $-$ M$_k$')
    ax = axs[1, 0]
    ax.plot(t1, junctions)
    ax.set_title('2. 1D: volume balance residual\n(1D junction leak + round-off)')
    if have0d:
        ax = axs[0, 1]
        ax.plot(t, check3)
        ax.set_title('3. 0D: V$_{0D}$ + $\\Sigma_k$ M$_k$ $-$ initial')
        ax = axs[1, 1]
        ax.plot(t, dTotal, 'k', label='total: V$_{0D}$ + V$_{1D}$')
        if opn:
            ax.plot(t, dOpen, color='C0', label='1D open boundaries: $\\Sigma_j$ open$_j$')
        ax.plot(t, check3, color='C1', label='0D boundary modules (check 3)')
        ax.plot(t, dResid1D, '--', color='C2', label='1D volume balance residual (check 2)')
        ax.legend(fontsize='small')
        ax.set_title('4. Total volume and its parts (change since first output)')
    for ax in axs.flat:
        ax.set_ylabel('volume [m$^3$]')
        ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel('t [s]')
    fig.tight_layout()
    out = args.out if args.out else os.path.join(os.path.dirname(os.path.abspath(path1d)), 'coupling_volume_checks.png')
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
