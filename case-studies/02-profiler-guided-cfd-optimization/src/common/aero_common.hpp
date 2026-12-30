#pragma once

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace aero {

// 64-byte aligned contiguous buffer for cache-line and AVX-512 ZMM alignment
template <typename T>
struct AlignedBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t n) { allocate(n); }
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr; o.count = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) { release(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }

    void allocate(size_t n) {
        release();
        count = n;
        size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
        if (!ptr) {
            std::fprintf(stderr, "aligned_alloc(%zu) failed\n", bytes);
            std::abort();
        }
    }

    void release() {
        if (ptr) { std::free(ptr); ptr = nullptr; }
        count = 0;
    }

    inline T* data() { return ptr; }
    inline const T* data() const { return ptr; }
    inline T& operator[](size_t i) { return ptr[i]; }
    inline const T& operator[](size_t i) const { return ptr[i]; }
};

// Physical constants for Mach 3.0 Woodward-Colella Forward-Facing Step
constexpr double GAMMA   = 1.4;
constexpr double GM1     = GAMMA - 1.0;
constexpr double INV_GM1 = 1.0 / GM1;
constexpr double RHO_INF = 1.4;
constexpr double U_INF   = 3.0;
constexpr double V_INF   = 0.0;
constexpr double P_INF   = 1.0;
constexpr double E_INF   = P_INF * INV_GM1 + 0.5 * RHO_INF * (U_INF * U_INF + V_INF * V_INF);

// Safe dummy state inside solid obstacle cells (p > 0, rho > 0, u=v=0)
constexpr double RHO_SOLID = RHO_INF;
constexpr double U_SOLID   = 0.0;
constexpr double V_SOLID   = 0.0;
constexpr double P_SOLID   = P_INF;
constexpr double E_SOLID   = P_SOLID * INV_GM1;

constexpr double LX = 3.0;
constexpr double LY = 1.0;
constexpr int NG = 2; // 2 ghost layers for 2nd-order MUSCL

// Consistent algorithmic FLOP estimate per fluid cell per RK2 step:
// 2 RK stages x (cons->prim + MUSCL x/y slopes + HLLC x/y fluxes + conservative update + dt scan)
// Note: Actual hardware/compiler FLOPs are also measured directly via Intel Advisor (-collect tripcounts -flop).
constexpr double ALGO_FLOPS_PER_CELL_STEP = 560.0;

struct SimConfig {
    int nx = 1200;
    int ny = 400;
    int steps = 300;       // If > 0, run fixed number of steps
    double t_end = -1.0;   // If > 0 and steps <= 0, run until physical time t_end
    double cfl = 0.4;
    int px = 0;
    int py = 0;
    std::string snapshot_path;
    std::string version = "v0";
    bool quiet = false;
};

inline void parse_args(int argc, char** argv, SimConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", name);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            return argv[++i];
        };
        if (arg == "--nx") cfg.nx = std::atoi(need_val("--nx"));
        else if (arg == "--ny") cfg.ny = std::atoi(need_val("--ny"));
        else if (arg == "--steps") cfg.steps = std::atoi(need_val("--steps"));
        else if (arg == "--t-end") cfg.t_end = std::atof(need_val("--t-end"));
        else if (arg == "--cfl") cfg.cfl = std::atof(need_val("--cfl"));
        else if (arg == "--px") cfg.px = std::atoi(need_val("--px"));
        else if (arg == "--py") cfg.py = std::atoi(need_val("--py"));
        else if (arg == "--snapshot") cfg.snapshot_path = need_val("--snapshot");
        else if (arg == "--quiet") cfg.quiet = true;
    }
    if (cfg.t_end > 0.0 && cfg.steps == 300) {
        // Check if --steps wasn't explicitly changed when --t-end was passed
        bool steps_explicit = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--steps") == 0) steps_explicit = true;
        }
        if (!steps_explicit) cfg.steps = 0;
    }
}

struct CartDomain {
    MPI_Comm cart_comm = MPI_COMM_WORLD;
    int rank = 0;
    int nprocs = 1;
    int px = 1;
    int py = 1;
    int rx = 0;
    int ry = 0;

    int nbr_left = MPI_PROC_NULL;
    int nbr_right = MPI_PROC_NULL;
    int nbr_bottom = MPI_PROC_NULL;
    int nbr_top = MPI_PROC_NULL;

    int nx_glob = 0;
    int ny_glob = 0;
    int nx_loc = 0;
    int ny_loc = 0;
    int nx_tot = 0;
    int ny_tot = 0;
    int i0 = 0;
    int j0 = 0;

    int step_i_glob = 0; // x >= 0.6 -> ig >= nx_glob / 5
    int step_j_glob = 0; // y <  0.2 -> jg <  ny_glob / 5

    double dx = 0.0;
    double dy = 0.0;
    long long fluid_cells_glob = 0;

    inline bool is_solid_global(int ig, int jg) const {
        return (ig >= step_i_glob) && (jg < step_j_glob);
    }

    inline bool is_solid_local(int i, int j) const {
        int ig = i0 + (i - NG);
        int jg = j0 + (j - NG);
        return is_solid_global(ig, jg);
    }
};

inline void split_1d(int n_glob, int p, int coord, int& n_loc, int& start) {
    int base = n_glob / p;
    int rem  = n_glob % p;
    n_loc = base + (coord < rem ? 1 : 0);
    start = coord * base + std::min(coord, rem);
}

inline void choose_proc_grid(int nprocs, int nx, int ny, int& px, int& py) {
    if (px > 0 && py > 0) {
        if (px * py != nprocs) {
            std::fprintf(stderr, "Error: px*py (%d*%d) != nprocs (%d)\n", px, py, nprocs);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        return;
    }
    // Choose factorization px * py == nprocs minimizing subdomain perimeter (nx/px + ny/py)
    double best_cost = 1e30;
    int best_px = nprocs, best_py = 1;
    for (int f = 1; f * f <= nprocs; ++f) {
        if (nprocs % f == 0) {
            int c1 = f;
            int c2 = nprocs / f;
            double perim1 = static_cast<double>(nx) / c1 + static_cast<double>(ny) / c2;
            if (perim1 < best_cost) {
                best_cost = perim1;
                best_px = c1;
                best_py = c2;
            }
            double perim2 = static_cast<double>(nx) / c2 + static_cast<double>(ny) / c1;
            if (perim2 < best_cost) {
                best_cost = perim2;
                best_px = c2;
                best_py = c1;
            }
        }
    }
    px = best_px;
    py = best_py;
}

inline CartDomain init_cart_domain(MPI_Comm comm, const SimConfig& cfg) {
    CartDomain dom;
    int world_rank, world_size;
    MPI_Comm_rank(comm, &world_rank);
    MPI_Comm_size(comm, &world_size);

    dom.nx_glob = cfg.nx;
    dom.ny_glob = cfg.ny;
    dom.px = cfg.px;
    dom.py = cfg.py;
    choose_proc_grid(world_size, cfg.nx, cfg.ny, dom.px, dom.py);

    int dims[2] = {dom.px, dom.py};
    int periods[2] = {0, 0};
    MPI_Cart_create(comm, 2, dims, periods, 1, &dom.cart_comm);

    MPI_Comm_rank(dom.cart_comm, &dom.rank);
    MPI_Comm_size(dom.cart_comm, &dom.nprocs);

    int coords[2];
    MPI_Cart_coords(dom.cart_comm, dom.rank, 2, coords);
    dom.rx = coords[0];
    dom.ry = coords[1];

    MPI_Cart_shift(dom.cart_comm, 0, 1, &dom.nbr_left, &dom.nbr_right);
    MPI_Cart_shift(dom.cart_comm, 1, 1, &dom.nbr_bottom, &dom.nbr_top);

    split_1d(dom.nx_glob, dom.px, dom.rx, dom.nx_loc, dom.i0);
    split_1d(dom.ny_glob, dom.py, dom.ry, dom.ny_loc, dom.j0);

    dom.nx_tot = dom.nx_loc + 2 * NG;
    dom.ny_tot = dom.ny_loc + 2 * NG;

    dom.step_i_glob = dom.nx_glob / 5; // x = 0.6 / 3.0
    dom.step_j_glob = dom.ny_glob / 5; // y = 0.2 / 1.0

    dom.dx = LX / static_cast<double>(dom.nx_glob);
    dom.dy = LY / static_cast<double>(dom.ny_glob);

    long long total_cells = static_cast<long long>(dom.nx_glob) * dom.ny_glob;
    long long solid_cells = static_cast<long long>(dom.nx_glob - dom.step_i_glob) * dom.step_j_glob;
    dom.fluid_cells_glob = total_cells - solid_cells;
    return dom;
}

struct FieldDiagnostics {
    double mass = 0.0;
    double momx = 0.0;
    double momy = 0.0;
    double energy = 0.0;
    double l2_rho = 0.0;
    double l2_u = 0.0;
    double l2_v = 0.0;
    double l2_p = 0.0;
    double min_p = 1e30;
    double max_rho = 0.0;
    double max_mach = 0.0;
};

struct TimingMetrics {
    double total_wall_s = 0.0;
    double recon_s = 0.0;
    double flux_s = 0.0;
    double update_s = 0.0;
    double halo_s = 0.0;
    double allreduce_s = 0.0;
};

inline void reduce_diagnostics(const CartDomain& dom, const FieldDiagnostics& loc, FieldDiagnostics& glob) {
    double sums_in[8] = {
        loc.mass, loc.momx, loc.momy, loc.energy,
        loc.l2_rho, loc.l2_u, loc.l2_v, loc.l2_p
    };
    double sums_out[8] = {0};
    MPI_Allreduce(sums_in, sums_out, 8, MPI_DOUBLE, MPI_SUM, dom.cart_comm);

    double max_in[2] = {loc.max_rho, loc.max_mach};
    double max_out[2] = {0};
    MPI_Allreduce(max_in, max_out, 2, MPI_DOUBLE, MPI_MAX, dom.cart_comm);

    double min_p_out = 0.0;
    MPI_Allreduce(&loc.min_p, &min_p_out, 1, MPI_DOUBLE, MPI_MIN, dom.cart_comm);

    double cell_area = dom.dx * dom.dy;
    glob.mass   = sums_out[0] * cell_area;
    glob.momx   = sums_out[1] * cell_area;
    glob.momy   = sums_out[2] * cell_area;
    glob.energy = sums_out[3] * cell_area;

    double inv_n = 1.0 / static_cast<double>(dom.fluid_cells_glob);
    glob.l2_rho = std::sqrt(sums_out[4] * inv_n);
    glob.l2_u   = std::sqrt(sums_out[5] * inv_n);
    glob.l2_v   = std::sqrt(sums_out[6] * inv_n);
    glob.l2_p   = std::sqrt(sums_out[7] * inv_n);

    glob.min_p    = min_p_out;
    glob.max_rho  = max_out[0];
    glob.max_mach = max_out[1];
}

inline void print_summary(
    const CartDomain& dom,
    const SimConfig& cfg,
    int omp_threads,
    int steps_done,
    double t_curr,
    const TimingMetrics& tm,
    const FieldDiagnostics& diag
) {
    // Reduce max walltimes across ranks
    double t_in[6] = {tm.total_wall_s, tm.recon_s, tm.flux_s, tm.update_s, tm.halo_s, tm.allreduce_s};
    double t_max[6] = {0};
    MPI_Reduce(t_in, t_max, 6, MPI_DOUBLE, MPI_MAX, 0, dom.cart_comm);

    if (dom.rank == 0) {
        double wall = t_max[0];
        double total_cell_updates = static_cast<double>(dom.fluid_cells_glob) * static_cast<double>(steps_done);
        double mcells_per_s = (wall > 0.0) ? (total_cell_updates / (wall * 1e6)) : 0.0;
        double gflops_algo  = (wall > 0.0) ? (total_cell_updates * ALGO_FLOPS_PER_CELL_STEP / (wall * 1e9)) : 0.0;

        if (!cfg.quiet) {
            std::printf("========================================================================\n");
            std::printf("AeroEuler2D (%s) | Grid: %dx%d (%lld fluid cells) | Decomp: %dx%d MPI x %d OMP\n",
                        cfg.version.c_str(), dom.nx_glob, dom.ny_glob, dom.fluid_cells_glob,
                        dom.px, dom.py, omp_threads);
            std::printf("Steps: %d | SimTime: %.6f | Walltime: %.6f s | Throughput: %.3f MCells/s | Est: %.3f GFLOP/s\n",
                        steps_done, t_curr, wall, mcells_per_s, gflops_algo);
            std::printf("Breakdown (max rank s): recon=%.4f  flux=%.4f  update=%.4f  halo=%.4f  allreduce=%.4f\n",
                        t_max[1], t_max[2], t_max[3], t_max[4], t_max[5]);
            std::printf("Conservation: mass=%.12e momx=%.12e momy=%.12e energy=%.12e\n",
                        diag.mass, diag.momx, diag.momy, diag.energy);
            std::printf("Field L2:     rho=%.12e u=%.12e v=%.12e p=%.12e\n",
                        diag.l2_rho, diag.l2_u, diag.l2_v, diag.l2_p);
            std::printf("Extrema:      min_p=%.10f max_rho=%.10f max_mach=%.10f\n",
                        diag.min_p, diag.max_rho, diag.max_mach);
            std::printf("========================================================================\n");
        }
        std::printf("CSV_SUMMARY,%s,%d,%d,%lld,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.12e,%.12e,%.12e,%.12e\n",
                    cfg.version.c_str(), dom.nx_glob, dom.ny_glob, dom.fluid_cells_glob,
                    dom.nprocs, omp_threads, dom.nprocs * omp_threads, steps_done,
                    t_curr, wall, mcells_per_s, gflops_algo,
                    t_max[1], t_max[2], t_max[3], t_max[4], t_max[5],
                    diag.l2_rho, diag.l2_u, diag.l2_v, diag.l2_p);
        std::fflush(stdout);
    }
}

// Writes interior primitive fields (rho, u, v, p) in row-major global order [jg * nx_glob + ig]
inline void write_snapshot_mpi(
    const CartDomain& dom,
    const std::string& path,
    double t_curr,
    const std::vector<double>& rho_loc,
    const std::vector<double>& u_loc,
    const std::vector<double>& v_loc,
    const std::vector<double>& p_loc
) {
    if (path.empty()) return;

    int meta[4] = {dom.i0, dom.j0, dom.nx_loc, dom.ny_loc};
    size_t nloc = static_cast<size_t>(dom.nx_loc) * dom.ny_loc;
    std::vector<double> pack(4 * nloc);
    std::memcpy(pack.data() + 0 * nloc, rho_loc.data(), nloc * sizeof(double));
    std::memcpy(pack.data() + 1 * nloc, u_loc.data(),   nloc * sizeof(double));
    std::memcpy(pack.data() + 2 * nloc, v_loc.data(),   nloc * sizeof(double));
    std::memcpy(pack.data() + 3 * nloc, p_loc.data(),   nloc * sizeof(double));

    if (dom.rank == 0) {
        size_t nglob = static_cast<size_t>(dom.nx_glob) * dom.ny_glob;
        std::vector<double> g_rho(nglob), g_u(nglob), g_v(nglob), g_p(nglob);

        auto scatter_block = [&](const int m[4], const double* buf) {
            int bi0 = m[0], bj0 = m[1], bnx = m[2], bny = m[3];
            size_t bn = static_cast<size_t>(bnx) * bny;
            for (int jj = 0; jj < bny; ++jj) {
                int jg = bj0 + jj;
                size_t goff = static_cast<size_t>(jg) * dom.nx_glob + bi0;
                size_t loff = static_cast<size_t>(jj) * bnx;
                std::memcpy(&g_rho[goff], buf + 0 * bn + loff, bnx * sizeof(double));
                std::memcpy(&g_u[goff],   buf + 1 * bn + loff, bnx * sizeof(double));
                std::memcpy(&g_v[goff],   buf + 2 * bn + loff, bnx * sizeof(double));
                std::memcpy(&g_p[goff],   buf + 3 * bn + loff, bnx * sizeof(double));
            }
        };

        scatter_block(meta, pack.data());
        for (int src = 1; src < dom.nprocs; ++src) {
            int rmeta[4];
            MPI_Recv(rmeta, 4, MPI_INT, src, 900, dom.cart_comm, MPI_STATUS_IGNORE);
            size_t rn = static_cast<size_t>(rmeta[2]) * rmeta[3];
            std::vector<double> rbuf(4 * rn);
            MPI_Recv(rbuf.data(), static_cast<int>(4 * rn), MPI_DOUBLE, src, 901, dom.cart_comm, MPI_STATUS_IGNORE);
            scatter_block(rmeta, rbuf.data());
        }

        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) {
            std::fprintf(stderr, "Failed to open snapshot file: %s\n", path.c_str());
        } else {
            int32_t hdr_i[4] = {dom.nx_glob, dom.ny_glob, dom.step_i_glob, dom.step_j_glob};
            double hdr_d[3] = {t_curr, dom.dx, dom.dy};
            std::fwrite(hdr_i, sizeof(int32_t), 4, fp);
            std::fwrite(hdr_d, sizeof(double), 3, fp);
            std::fwrite(g_rho.data(), sizeof(double), nglob, fp);
            std::fwrite(g_u.data(),   sizeof(double), nglob, fp);
            std::fwrite(g_v.data(),   sizeof(double), nglob, fp);
            std::fwrite(g_p.data(),   sizeof(double), nglob, fp);
            std::fclose(fp);
        }
    } else {
        MPI_Send(meta, 4, MPI_INT, 0, 900, dom.cart_comm);
        MPI_Send(pack.data(), static_cast<int>(4 * nloc), MPI_DOUBLE, 0, 901, dom.cart_comm);
    }
}

inline void apply_physical_bcs_soa(
    const CartDomain& dom,
    int stride,
    double* __restrict__ rho,
    double* __restrict__ rhou,
    double* __restrict__ rhov,
    double* __restrict__ E
) {
    if (dom.rx == 0) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * stride;
            for (int g = 0; g < NG; ++g) {
                rho[row + g]  = RHO_INF;
                rhou[row + g] = RHO_INF * U_INF;
                rhov[row + g] = 0.0;
                E[row + g]    = E_INF;
            }
        }
    }
    if (dom.rx == dom.px - 1) {
        const int src_i = NG + dom.nx_loc - 1;
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * stride;
            double r0 = rho[row + src_i], u0 = rhou[row + src_i],
                   v0 = rhov[row + src_i], e0 = E[row + src_i];
            for (int g = 0; g < NG; ++g) {
                int dst = row + NG + dom.nx_loc + g;
                rho[dst] = r0; rhou[dst] = u0; rhov[dst] = v0; E[dst] = e0;
            }
        }
    }
    if (dom.ry == 0) {
        const int i_end = std::min(NG + dom.nx_loc, NG + (dom.step_i_glob - dom.i0));
        for (int g = 0; g < NG; ++g) {
            int src_row = (NG + (NG - 1 - g)) * stride;
            int dst_row = g * stride;
            for (int i = NG; i < i_end; ++i) {
                rho[dst_row + i]  = rho[src_row + i];
                rhou[dst_row + i] = rhou[src_row + i];
                rhov[dst_row + i] = -rhov[src_row + i];
                E[dst_row + i]    = E[src_row + i];
            }
        }
    }
    if (dom.ry == dom.py - 1) {
        for (int g = 0; g < NG; ++g) {
            int src_row = (NG + dom.ny_loc - 1 - g) * stride;
            int dst_row = (NG + dom.ny_loc + g) * stride;
            for (int i = NG; i < NG + dom.nx_loc; ++i) {
                rho[dst_row + i]  = rho[src_row + i];
                rhou[dst_row + i] = rhou[src_row + i];
                rhov[dst_row + i] = -rhov[src_row + i];
                E[dst_row + i]    = E[src_row + i];
            }
        }
    }
}

inline void finalize_diagnostics_and_snapshot_soa(
    const CartDomain& dom,
    const SimConfig& cfg,
    int stride,
    int omp_threads,
    int steps_done,
    double t_curr,
    const TimingMetrics& tm,
    const double* rho,
    const double* rhou,
    const double* rhov,
    const double* E
) {
    FieldDiagnostics loc, glob;
    std::vector<double> snap_rho, snap_u, snap_v, snap_p;
    bool do_snap = !cfg.snapshot_path.empty();
    if (do_snap) {
        size_t nloc = static_cast<size_t>(dom.nx_loc) * dom.ny_loc;
        snap_rho.resize(nloc); snap_u.resize(nloc); snap_v.resize(nloc); snap_p.resize(nloc);
    }

    for (int j = 0; j < dom.ny_loc; ++j) {
        int jj = NG + j;
        int row = jj * stride;
        for (int i = 0; i < dom.nx_loc; ++i) {
            int ii = NG + i;
            double r = rho[row + ii];
            double inv_r = 1.0 / r;
            double u = rhou[row + ii] * inv_r;
            double v = rhov[row + ii] * inv_r;
            double p = GM1 * (E[row + ii] - 0.5 * r * (u * u + v * v));
            if (do_snap) {
                size_t idx = static_cast<size_t>(j) * dom.nx_loc + i;
                snap_rho[idx] = r; snap_u[idx] = u; snap_v[idx] = v; snap_p[idx] = p;
            }
            if (!dom.is_solid_local(ii, jj)) {
                double cs = std::sqrt(GAMMA * p * inv_r);
                double mach = std::sqrt(u * u + v * v) / cs;
                loc.mass   += r;
                loc.momx   += rhou[row + ii];
                loc.momy   += rhov[row + ii];
                loc.energy += E[row + ii];
                loc.l2_rho += r * r;
                loc.l2_u   += u * u;
                loc.l2_v   += v * v;
                loc.l2_p   += p * p;
                loc.min_p    = std::min(loc.min_p, p);
                loc.max_rho  = std::max(loc.max_rho, r);
                loc.max_mach = std::max(loc.max_mach, mach);
            }
        }
    }

    reduce_diagnostics(dom, loc, glob);
    print_summary(dom, cfg, omp_threads, steps_done, t_curr, tm, glob);
    if (do_snap) {
        write_snapshot_mpi(dom, cfg.snapshot_path, t_curr, snap_rho, snap_u, snap_v, snap_p);
    }
}

} // namespace aero
