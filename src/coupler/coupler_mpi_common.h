// coupler_mpi_common.h
// Shared definitions for the MPI-based 1d-0d coupling.
//
// Used by:
//   - the coupler (src/coupler/coupler.cpp);
//   - the generated 0d solver (main0d.cpp / model0d.cc), which gets a copy of this file
//     in its generated folder (see CVSCppGenerator.py);
//   - the Python 1d solver (run1DBFmodel.py, in its own repository: solver1d_path of the coupler configuration file):
//     its auxMPIFunctions.py duplicates the constants below.
//     KEEP THEM IN SYNC.
//
// The three programs are started together by a single mpirun (MPMD launch), e.g.
//   mpirun -np 1 ./coupler config.json : -np 1 ./main0d -coupled 1 ... : -np 1 python run1DBFmodel.py --coupled ...
// (see src/coupler/launch_coupled_mpi.bash).
// Every message goes through the coupler: the 0d and 1d solvers never talk to each other directly.

#pragma once

#include <mpi.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <map>
#include <stdexcept>

// Each program identifies itself with a fixed "color". Using fixed colors (rather than
// MPI_APPNUM) means that the order of the programs on the mpirun line does not matter.
enum CouplingColor {
    COLOR_COUPLER  = 0,
    COLOR_SOLVER0D = 1,
    COLOR_SOLVER1D = 2,
    NUM_COLORS     = 3
};

// Message tags. The direction of a message is given by its source and destination,
// so the same tag is used both ways (e.g. TAG_DT: 0d -> coupler and coupler -> 0d).
// The time step messages at the start of a global time step (TAG_DT_STEP) have their own tag,
// distinct from the ones within the time step (TAG_DT), so that the coupler detects (and aborts)
// a solver that starts a new time step without completing the previous one, instead of deadlocking.
enum CouplingTag {
    TAG_CONFIG  = 1,   // coupler -> 0d/1d : handshake, COUPLING_CONFIG_LENGTH doubles
                       //                    {N1d0d, number of global connections, T0, pre_time, sim_time, COUPLING_TOL_TIME,
                       //                     coupling_save_time(pre_time), coupling_end_time(pre_time, sim_time),
                       //                     PETSc scheme code (see CouplingPetscScheme), N1d0dTot, COUPLING_PROTOCOL_VERSION}
    TAG_CONN    = 3,   // coupler -> 0d/1d : right after TAG_CONFIG, the 1d-0d connections of the coupler's connections file,
                       //                    N1d0dTot x COUPLING_CONN_NFIELDS values, row-major (see COUPLING_CONN_FIELDS)
    TAG_DONE    = 2,   // 0d/1d -> coupler : the solver has completed its time loop {final time, 0}
                       //                    (the coupler aborts the job if the 0d solver stops before the end time)
    TAG_DT      = 10,  // 0d <-> coupler <-> 1d : {time, time step} within a global time step: {time t of an evaluation
                       //                         of the 0d right-hand side, t - t^n}, or {time reached, COUPLING_END_OF_STEP}
                       //                         at its end
    TAG_DT_STEP = 11,  // 0d <-> coupler <-> 1d : {time, time step} at the start of a global time step
    TAG_DATA    = 20,  // 0d <-> coupler <-> 1d : N1d0d x COUPLING_DATA_LENGTH values (row-major),
                       //                         one row per one-to-one 1d-0d connection
    TAG_VOL     = 30,  // 1d -> coupler -> 0d : number of global connections x COUPLING_DATA_LENGTH values (row-major),
                       //                       one row per global connection (see "Global connections" below)
    TAG_FLUX    = 40   // 0d -> coupler -> 1d : N1d0d x COUPLING_DATA_LENGTH values (row-major), once per global time step,
                       //                       right after the end-of-step TAG_DT: one row {dM_k, M_k} [m3] per one-to-one
                       //                       1d-0d connection k (see "1d-0d flux accumulators" below)
};

constexpr int COUPLING_DATA_LENGTH   = 2;  // doubles per time/time step message and per 1d-0d connection
constexpr int COUPLING_CONFIG_LENGTH = 11; // doubles in the TAG_CONFIG handshake message
constexpr int COUPLING_CONFIG_PETSC_SCHEME = 8; // position of the PETSc scheme code in the TAG_CONFIG message
constexpr int COUPLING_CONFIG_PROTOCOL_VERSION = 10; // position of the protocol version in the TAG_CONFIG message

// Version of the message protocol, sent by the coupler in the handshake and checked by both solvers, so that a solver
// built for another protocol stops at start-up instead of failing later on an unexpected message:
// 2: with the 1d-0d flux accumulators (TAG_FLUX, and {t, t - t^n} in every TAG_DT of an evaluation); before it, the
// handshake had 10 values and no version. The 1d solver has the same value (PROTOCOL_VERSION in auxMPIFunctions.py):
// KEEP THEM IN SYNC.
constexpr int COUPLING_PROTOCOL_VERSION = 2;

// 1d-0d flux accumulators: the 0d model integrates, together with its own states and by the same ODE solver, 
// one accumulator M_k per one-to-one connection k, with dM_k/dt = the flow from the 0d model into the node of the connection,
// taken from the same variable as its volume equation. 
// dM_k = M_k(t^{n+1}) - M_k(t^n) is then exactly the volume that the ODE solver moved out of the 0d volumes
// through the connection in the global time step, whatever its tolerances, Newton iterations, history or retried steps.
// The 0d solver sends {dM_k, M_k} at the end of each global time step (TAG_FLUX), and the 1d solver imposes dM_k as the
// volume through the boundary faces of its vessels at the node: both solvers then move the same volume through each
// 1d-0d interface, to round-off. Within the global time step, every evaluation of the 0d right-hand side still exchanges
// its values with the 1d solver (TAG_DT, TAG_DATA), which answers at the time of the evaluation.

constexpr double COUPLING_END_OF_STEP = -999.0; // time step value of the TAG_DT message that ends a global time step

// Time synchronisation, checked by the coupler (which aborts the job on any mismatch):
// - at the start of each global time step, the 0d solver proposes {its time, its time step}, and the
//   1d solver replies with {its time, agreed time step}: the two times must agree within COUPLING_TOL_TIME,
//   and the agreed time step must be > 0 and not larger than the proposed one. The 0d solver then
//   continues from the agreed time, so that round-off differences between the solvers cannot accumulate;
// - within the global time step, the 0d solver evaluates its right-hand side only at times in [time, time + dt];
// - at the end of the global time step, the 0d solver must have reached time + dt;
// - at the end of the simulation, both solvers must stop at the same time (see coupling_end_time()).

// Tolerance used to round and compare times. The coupler and both solvers must use the same
// value, because the coupler rounds and clamps the 0d times with it.
// - The generated coupled 0d model (main0d.cpp, model0d.cc) uses this constant, and checks in
//   the handshake that the coupler has the same value.
// - The 1d solver receives it from the coupler in the handshake (Python cannot include this
//   header), and uses it instead of tolTime from its input.ini.
// A fully 0d model (no coupler, so no MPI and no copy of this header) uses TOL_TIME from
// CVSCppGenerator.py instead, and a 1d-only run uses tolTime from its input.ini.
constexpr double COUPLING_TOL_TIME = 1e-11; // 1e-13

// Inverse of COUPLING_TOL_TIME, rounded to an integer (1e11 for 1e-11), used to round times.
inline const double COUPLING_INV_TOL_TIME = std::round(1.0 / COUPLING_TOL_TIME);

// Round a time to the grid of COUPLING_TOL_TIME. All the times exchanged by the coupler and the solvers
// are rounded with this function, which gives exactly the same result (bit for bit) in:
// - the coupler and the coupled 0d solver (this function; Model0d::roundTime() calls it);
// - the 1d solver: round_time() in auxMPIFunctions.py, with invTolTime = inv_tol_time(tolTime).
// KEEP THEM IN SYNC. Two details make the C++ and Python results identical:
// - halves are rounded away from zero, as std::round does (Python's round() rounds them to even);
// - the time is multiplied and divided by the integer COUPLING_INV_TOL_TIME (exact in floating point),
//   rather than divided and multiplied by COUPLING_TOL_TIME (inexact), so that e.g. 0.003 stays 0.003.
inline double coupling_round_time(double t)
{
    return std::round(t * COUPLING_INV_TOL_TIME) / COUPLING_INV_TOL_TIME;
}

// Time window of a coupled simulation, set by pre_time and sim_time of the user inputs (yaml file), as for the
// other model types of circulatory_autogen: the solvers run from 0 to the end time pre_time + sim_time, and save
// their results from the save time pre_time. Both times are rounded with COUPLING_TOL_TIME.
// They are computed by the coupler and the 0d solver, which checks in the handshake that the coupler has the same
// values. The 1d solver receives them from the coupler in the handshake (like COUPLING_TOL_TIME), so that all
// three programs use exactly the same times. Each solver:
// - saves its results at the output times >= save time - COUPLING_TOL_TIME;
// - stops after the time step that reaches the end time: time >= end time - COUPLING_TOL_TIME
//   (the coupler aborts the job if the 0d solver stops before).
// The cardiac period T0 (parameter T of the model) does not set the time window: the 1d solver uses it as the
// period of its prescribed boundary conditions (e.g. the inflow), and the number of cardiac cycles simulated is
// (pre_time + sim_time)/T0.
inline double coupling_save_time(double pre_time)
{
    return coupling_round_time(pre_time);
}

inline double coupling_end_time(double pre_time, double sim_time)
{
    return coupling_round_time(pre_time + sim_time);
}

// PETSc time integration scheme of a coupled simulation with the PETSc ODE solver: the 0d and the 1d solvers must use
// the same one. It is chosen at generation (petsc_solver in solver_info of the user inputs, see get_petsc_solver() in
// CVSCppGenerator.py), which writes it in:
// - the coupler configuration file (PETSc_solver), read by the coupler;
// - the 0d solver, built with it (#define SOLVER_CN, SOLVER_BDF1 or SOLVER_BDF2 in model0d.cc);
// - the 1d input file (PETSc_solver in [numerics] of input.ini), read by the 1d solver.
// The coupler sends the code of its scheme in the handshake (PETSC_SCHEME_NONE if the ODE solver is not PETSc), and
// both solvers check that it is their own. The 1d solver uses the same codes (PETSC_SCHEME_CODES in
// auxMPIFunctions.py): KEEP THEM IN SYNC.
enum CouplingPetscScheme {
    PETSC_SCHEME_NONE = 0, // the ODE solver is not PETSc
    PETSC_SCHEME_BDF1 = 1, // BDF order 1 (backward Euler)
    PETSC_SCHEME_CN   = 2, // Crank-Nicolson
    PETSC_SCHEME_BDF2 = 3  // BDF order 2
};

// Code of a scheme name ("BDF1", "CN" or "BDF2"), -1 if the name is not one of them.
inline int coupling_petsc_scheme_code(const std::string& name)
{
    if (name == "BDF1") return PETSC_SCHEME_BDF1;
    if (name == "CN")   return PETSC_SCHEME_CN;
    if (name == "BDF2") return PETSC_SCHEME_BDF2;
    return -1;
}

// Name of a scheme code, for the messages.
inline const char* coupling_petsc_scheme_name(int code)
{
    switch (code) {
        case PETSC_SCHEME_NONE: return "none (the ODE solver is not PETSc)";
        case PETSC_SCHEME_BDF1: return "BDF1";
        case PETSC_SCHEME_CN:   return "CN";
        case PETSC_SCHEME_BDF2: return "BDF2";
        default:                return "unknown";
    }
}

// 1d-0d connections, checked at start-up. The coupler reads them from the connections file of the 0d model
// (<networkName>_coupler1d0d.json in its inputFold, written at generation) and sends them to both solvers (TAG_CONN):
// - the 0d solver compares all the fields with the connections compiled into it at generation (a difference means that
//   main0d was not rebuilt after the model was regenerated, or that the file was edited);
// - the 1d solver compares the fields it uses with its own copy of the file (in the input_files folder of the 1d run),
//   which can come from another generation (e.g. with generate_1d: False in the user inputs).
// Each connection ("1", "2", ... in the file) is sent as its values of these fields, -1 for a field it does not have.
// The 1d solver has the same list (CONN_FIELDS in auxMPIFunctions.py): KEEP THEM IN SYNC (and add new fields to both).
inline const char* const COUPLING_CONN_FIELDS[] = {
    "vess1d_idx", "vess1d_bc_in0_or_out1", "vess0d_idx", "cellml_idx", "cellml_bc_in0_or_out1",
    "cellml_bc_flow0_or_press1", "port_idx", "port_flow0_or_press1", "port_state0_or_var1", "R_T_variable_idx",
    "pressure_bc_as_flow_bc", "port_volume_sum"
};
constexpr int COUPLING_CONN_NFIELDS = sizeof(COUPLING_CONN_FIELDS)/sizeof(COUPLING_CONN_FIELDS[0]);

// Global connections: connections of the 0d model with the whole 1d model, not with one 1d vessel end (vess1d_idx = -1
// in the connections file). They come after all the one-to-one connections in the connections file. Their values are
// exchanged in one TAG_VOL message, 1d -> coupler -> 0d, with one row of COUPLING_DATA_LENGTH values per global
// connection in the order of the connections file: once at start-up (initial values), then at the end of each global
// time step. Types of global connections currently implemented (see coupling_connection_type() below):
// - volume sum (port_volume_sum = 1 in the connections file): {total blood volume of the 1d model [m3], 0}.
// A global connection of another type stops the coupled run at start-up (add its type here, in the 1d solver and in
// the 0d generator together). The 1d solver has the same rules (connection_type() in auxMPIFunctions.py): KEEP THEM IN SYNC.
enum CouplingConnectionType {
    COUPLING_CONN_ONE_TO_ONE        = 0,  // between a 1d vessel end and a 0d module (exchanged in TAG_DATA)
    COUPLING_CONN_GLOBAL_VOLUME_SUM = 1   // global: total blood volume of the 1d model (exchanged in TAG_VOL)
};

// Type of a connection of the connections file, or an exception with the reason if it has none of the types above.
inline CouplingConnectionType coupling_connection_type(const std::map<std::string, int>& conn)
{
    auto field = [&](const char* name) { auto it = conn.find(name); return it == conn.end() ? -1 : it->second; };
    if (conn.find("vess1d_idx") == conn.end()) {
        throw std::runtime_error("the connection has no vess1d_idx field");
    }
    if (field("vess1d_idx") >= 0) {
        if (field("port_volume_sum") == 1) {
            throw std::runtime_error("a connection with a 1d vessel (vess1d_idx >= 0) cannot be a volume sum connection");
        }
        return COUPLING_CONN_ONE_TO_ONE;
    }
    if (field("port_volume_sum") == 1) return COUPLING_CONN_GLOBAL_VOLUME_SUM;
    // This is where more types of global connections would be added.
    throw std::runtime_error("unknown type of global connection (vess1d_idx = -1): the only type of global connection is "
                             "the volume sum (port_volume_sum = 1)");
}

// Values of the fields of a connection, in the order of COUPLING_CONN_FIELDS (-1 for a field it does not have).
inline std::vector<double> coupling_connection_row(const std::map<std::string, int>& conn)
{
    std::vector<double> row(COUPLING_CONN_NFIELDS, -1.0);
    for (int f = 0; f < COUPLING_CONN_NFIELDS; ++f) {
        auto it = conn.find(COUPLING_CONN_FIELDS[f]);
        if (it != conn.end()) row[f] = static_cast<double>(it->second);
    }
    return row;
}

struct CouplingLayout {
    MPI_Comm local;          // communicator containing only this program's ranks
    int roots[NUM_COLORS];   // world rank of each program's rank 0 (-1 if absent): array with one entry per program, indexed by colour
};

// Collective over MPI_COMM_WORLD: every rank of every program must call this, right after
// MPI_Init (the Python side makes the same two calls, in the same order).
inline CouplingLayout setup_coupling(int my_color)
{
    CouplingLayout L;

    // 1) Split the world into one communicator per program.
    MPI_Comm_split(MPI_COMM_WORLD, my_color, 0, &L.local);

    // 2) Share everyone's color so each program can find the others' roots.
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    std::vector<int> colors(world_size);
    MPI_Allgather(&my_color, 1, MPI_INT, colors.data(), 1, MPI_INT, MPI_COMM_WORLD); // every rank sends its colour, and every rank receives the full list

    // Fill the roots array with the world rank of each program's rank 0
    for (int c = 0; c < NUM_COLORS; ++c) L.roots[c] = -1; // First, set all entries to -1
    for (int r = world_size - 1; r >= 0; --r)
        // Then, loop from the highest rank down to 0: the last write for each colour comes from its lowest rank (lowest rank of each color wins)
        if (colors[r] >= 0 && colors[r] < NUM_COLORS) L.roots[colors[r]] = r;

    return L;
}

// Command-line option of the coupler and of main0d: print the MPI version and exit, without starting MPI.
// src/coupler/launch_coupled_mpi.bash uses it to check, before launching a coupled run, that all the
// programs use the same MPI. It must be handled before MPI_Init.
constexpr const char* MPI_VERSION_OPTION = "--mpi-version";

// Print the MPI this program was built with (mpi.h at compile time) and the MPI library it runs with
// (loaded at run time), one per line. MPI_Get_library_version may be called before MPI_Init.
inline void print_mpi_version()
{
#if defined(OMPI_MAJOR_VERSION)
    std::printf("built with: Open MPI %d.%d.%d\n", OMPI_MAJOR_VERSION, OMPI_MINOR_VERSION, OMPI_RELEASE_VERSION);
#elif defined(MPICH_VERSION)
    std::printf("built with: MPICH %s\n", MPICH_VERSION);
#else
    std::printf("built with: unknown MPI implementation (MPI standard %d.%d)\n", MPI_VERSION, MPI_SUBVERSION);
#endif
    char version[MPI_MAX_LIBRARY_VERSION_STRING];
    int length = 0;
    MPI_Get_library_version(version, &length);
    version[std::strcspn(version, "\n")] = '\0';   // first line only
    std::printf("runs with: %s\n", version);
}
