#include "common/aero_common.hpp"
#include <omp.h>
#include <vector>

namespace {

using namespace aero;

// Naive Array-of-Structures (AoS) cell layout: 28 doubles + flags = 232 bytes/cell.
// Striding across cells in inner loops wastes cache lines and blocks SIMD vectorization.
struct Cell {
    double rho, rhou, rhov, E;
    double rho0, rhou0, rhov0, E0;
    double w_rho, w_u, w_v, w_p;
    double sx_rho, sx_u, sx_v, sx_p;
    double sy_rho, sy_u, sy_v, sy_p;
    double fx_rho, fx_rhou, fx_rhov, fx_E;
    double fy_rho, fy_rhou, fy_rhov, fy_E;
    int solid;
    int pad;
};

inline double minmod_branch(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (a > 0.0) ? std::min(a, b) : std::max(a, b);
}

// HLLC Riemann solver with naive std::pow and conditional branching
inline void hllc_flux_branch(
    double rhoL, double unL, double utL, double pL,
    double rhoR, double unR, double utR, double pR,
    double& f_rho, double& f_un, double& f_ut, double& f_E
) {
    double cL = std::pow(GAMMA * pL / rhoL, 0.5);
    double cR = std::pow(GAMMA * pR / rhoR, 0.5);
    double EL = pL * INV_GM1 + 0.5 * rhoL * (std::pow(unL, 2.0) + std::pow(utL, 2.0));
    double ER = pR * INV_GM1 + 0.5 * rhoR * (std::pow(unR, 2.0) + std::pow(utR, 2.0));

    double wL = std::pow(rhoL, 0.5);
    double wR = std::pow(rhoR, 0.5);
    double inv_w = 1.0 / (wL + wR);

    double HL = (EL + pL) / rhoL;
    double HR = (ER + pR) / rhoR;
    double u_hat = (wL * unL + wR * unR) * inv_w;
    double t_hat = (wL * utL + wR * utR) * inv_w;
    double H_hat = (wL * HL + wR * HR) * inv_w;
    double c2_hat = std::max(1e-12, GM1 * (H_hat - 0.5 * (std::pow(u_hat, 2.0) + std::pow(t_hat, 2.0))));
    double c_hat = std::pow(c2_hat, 0.5);

    double SL = std::min(unL - cL, u_hat - c_hat);
    double SR = std::max(unR + cR, u_hat + c_hat);

    double denom = rhoL * (SL - unL) - rhoR * (SR - unR);
    double S_star = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom;

    if (SL >= 0.0) {
        f_rho = rhoL * unL;
        f_un  = rhoL * unL * unL + pL;
        f_ut  = rhoL * unL * utL;
        f_E   = (EL + pL) * unL;
    } else if (S_star >= 0.0) {
        double p_star = pL + rhoL * (SL - unL) * (S_star - unL);
        double inv_d = 1.0 / (SL - S_star);
        double rho_s = rhoL * (SL - unL) * inv_d;
        double E_s   = ((SL - unL) * EL - pL * unL + p_star * S_star) * inv_d;
        f_rho = rhoL * unL + SL * (rho_s - rhoL);
        f_un  = rhoL * unL * unL + pL + SL * (rho_s * S_star - rhoL * unL);
        f_ut  = rhoL * unL * utL + SL * (rho_s * utL - rhoL * utL);
        f_E   = (EL + pL) * unL + SL * (E_s - EL);
    } else if (SR >= 0.0) {
        double p_star = pR + rhoR * (SR - unR) * (S_star - unR);
        double inv_d = 1.0 / (SR - S_star);
        double rho_s = rhoR * (SR - unR) * inv_d;
        double E_s   = ((SR - unR) * ER - pR * unR + p_star * S_star) * inv_d;
        f_rho = rhoR * unR + SR * (rho_s - rhoR);
        f_un  = rhoR * unR * unR + pR + SR * (rho_s * S_star - rhoR * unR);
        f_ut  = rhoR * unR * utR + SR * (rho_s * utR - rhoR * utR);
        f_E   = (ER + pR) * unR + SR * (E_s - ER);
    } else {
        f_rho = rhoR * unR;
        f_un  = rhoR * unR * unR + pR;
        f_ut  = rhoR * unR * utR;
        f_E   = (ER + pR) * unR;
    }
}

__attribute__((noinline))
void exchange_halo_blocking(const CartDomain& dom, std::vector<Cell>& grid) {
    const int nx_tot = dom.nx_tot;

    // Naive per-step heap allocations and blocking MPI_Sendrecv
    int x_count = 4 * NG * dom.ny_loc;
    std::vector<double> send_l(x_count), recv_l(x_count), send_r(x_count), recv_r(x_count);

    for (int j = 0; j < dom.ny_loc; ++j) {
        int jj = NG + j;
        for (int g = 0; g < NG; ++g) {
            const Cell& cl = grid[jj * nx_tot + (NG + g)];
            const Cell& cr = grid[jj * nx_tot + (NG + dom.nx_loc - NG + g)];
            int idx = 4 * (j * NG + g);
            send_l[idx + 0] = cl.rho;  send_l[idx + 1] = cl.rhou;
            send_l[idx + 2] = cl.rhov; send_l[idx + 3] = cl.E;
            send_r[idx + 0] = cr.rho;  send_r[idx + 1] = cr.rhou;
            send_r[idx + 2] = cr.rhov; send_r[idx + 3] = cr.E;
        }
    }

    MPI_Sendrecv(send_r.data(), x_count, MPI_DOUBLE, dom.nbr_right, 10,
                 recv_l.data(), x_count, MPI_DOUBLE, dom.nbr_left,  10,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_l.data(), x_count, MPI_DOUBLE, dom.nbr_left,  11,
                 recv_r.data(), x_count, MPI_DOUBLE, dom.nbr_right, 11,
                 dom.cart_comm, MPI_STATUS_IGNORE);

    if (dom.nbr_left != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int jj = NG + j;
            for (int g = 0; g < NG; ++g) {
                Cell& dst = grid[jj * nx_tot + g];
                int idx = 4 * (j * NG + g);
                dst.rho = recv_l[idx + 0]; dst.rhou = recv_l[idx + 1];
                dst.rhov = recv_l[idx + 2]; dst.E = recv_l[idx + 3];
            }
        }
    }
    if (dom.nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int jj = NG + j;
            for (int g = 0; g < NG; ++g) {
                Cell& dst = grid[jj * nx_tot + (NG + dom.nx_loc + g)];
                int idx = 4 * (j * NG + g);
                dst.rho = recv_r[idx + 0]; dst.rhou = recv_r[idx + 1];
                dst.rhov = recv_r[idx + 2]; dst.E = recv_r[idx + 3];
            }
        }
    }

    int y_count = 4 * dom.nx_loc * NG;
    std::vector<double> send_b(y_count), recv_b(y_count), send_t(y_count), recv_t(y_count);

    for (int g = 0; g < NG; ++g) {
        for (int i = 0; i < dom.nx_loc; ++i) {
            int ii = NG + i;
            const Cell& cb = grid[(NG + g) * nx_tot + ii];
            const Cell& ct = grid[(NG + dom.ny_loc - NG + g) * nx_tot + ii];
            int idx = 4 * (g * dom.nx_loc + i);
            send_b[idx + 0] = cb.rho;  send_b[idx + 1] = cb.rhou;
            send_b[idx + 2] = cb.rhov; send_b[idx + 3] = cb.E;
            send_t[idx + 0] = ct.rho;  send_t[idx + 1] = ct.rhou;
            send_t[idx + 2] = ct.rhov; send_t[idx + 3] = ct.E;
        }
    }

    MPI_Sendrecv(send_t.data(), y_count, MPI_DOUBLE, dom.nbr_top,    12,
                 recv_b.data(), y_count, MPI_DOUBLE, dom.nbr_bottom, 12,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_b.data(), y_count, MPI_DOUBLE, dom.nbr_bottom, 13,
                 recv_t.data(), y_count, MPI_DOUBLE, dom.nbr_top,    13,
                 dom.cart_comm, MPI_STATUS_IGNORE);

    if (dom.nbr_bottom != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            for (int i = 0; i < dom.nx_loc; ++i) {
                Cell& dst = grid[g * nx_tot + (NG + i)];
                int idx = 4 * (g * dom.nx_loc + i);
                dst.rho = recv_b[idx + 0]; dst.rhou = recv_b[idx + 1];
                dst.rhov = recv_b[idx + 2]; dst.E = recv_b[idx + 3];
            }
        }
    }
    if (dom.nbr_top != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            for (int i = 0; i < dom.nx_loc; ++i) {
                Cell& dst = grid[(NG + dom.ny_loc + g) * nx_tot + (NG + i)];
                int idx = 4 * (g * dom.nx_loc + i);
                dst.rho = recv_t[idx + 0]; dst.rhou = recv_t[idx + 1];
                dst.rhov = recv_t[idx + 2]; dst.E = recv_t[idx + 3];
            }
        }
    }

    // Physical boundary ghost strips
    if (dom.rx == 0) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            for (int g = 0; g < NG; ++g) {
                Cell& c = grid[j * nx_tot + g];
                c.rho = RHO_INF; c.rhou = RHO_INF * U_INF; c.rhov = 0.0; c.E = E_INF;
            }
        }
    }
    if (dom.rx == dom.px - 1) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            const Cell& src = grid[j * nx_tot + (NG + dom.nx_loc - 1)];
            for (int g = 0; g < NG; ++g) {
                Cell& c = grid[j * nx_tot + (NG + dom.nx_loc + g)];
                c.rho = src.rho; c.rhou = src.rhou; c.rhov = src.rhov; c.E = src.E;
            }
        }
    }
    if (dom.ry == 0) {
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int ig = dom.i0 + (i - NG);
            if (ig < dom.step_i_glob) {
                for (int g = 0; g < NG; ++g) {
                    const Cell& src = grid[(NG + (NG - 1 - g)) * nx_tot + i];
                    Cell& dst = grid[g * nx_tot + i];
                    dst.rho = src.rho; dst.rhou = src.rhou; dst.rhov = -src.rhov; dst.E = src.E;
                }
            }
        }
    }
    if (dom.ry == dom.py - 1) {
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            for (int g = 0; g < NG; ++g) {
                const Cell& src = grid[(NG + dom.ny_loc - 1 - g) * nx_tot + i];
                Cell& dst = grid[(NG + dom.ny_loc + g) * nx_tot + i];
                dst.rho = src.rho; dst.rhou = src.rhou; dst.rhov = -src.rhov; dst.E = src.E;
            }
        }
    }
}

__attribute__((noinline))
void compute_primitives(const CartDomain& dom, std::vector<Cell>& grid) {
    const int nx_tot = dom.nx_tot;
    const int ny_tot = dom.ny_tot;
    // Suboptimal column-major traversal over row-major AoS layout
    for (int i = 0; i < nx_tot; ++i) {
        for (int j = 0; j < ny_tot; ++j) {
            Cell& c = grid[j * nx_tot + i];
            double inv_rho = 1.0 / c.rho;
            double u = c.rhou * inv_rho;
            double v = c.rhov * inv_rho;
            double ke = 0.5 * c.rho * (std::pow(u, 2.0) + std::pow(v, 2.0));
            double p = GM1 * (c.E - ke);
            c.w_rho = c.rho;
            c.w_u   = u;
            c.w_v   = v;
            c.w_p   = std::max(1e-12, p);
        }
    }
}

__attribute__((noinline))
void reconstruct_muscl(const CartDomain& dom, std::vector<Cell>& grid) {
    const int nx_tot = dom.nx_tot;
    // Suboptimal column-major loop order
    for (int i = 1; i < nx_tot - 1; ++i) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            Cell& c = grid[j * nx_tot + i];
            if (c.solid) {
                c.sx_rho = c.sx_u = c.sx_v = c.sx_p = 0.0;
                continue;
            }
            const Cell& cl = grid[j * nx_tot + (i - 1)];
            const Cell& cr = grid[j * nx_tot + (i + 1)];
            if (cl.solid || cr.solid) {
                c.sx_rho = c.sx_u = c.sx_v = c.sx_p = 0.0;
            } else {
                c.sx_rho = minmod_branch(c.w_rho - cl.w_rho, cr.w_rho - c.w_rho);
                c.sx_u   = minmod_branch(c.w_u   - cl.w_u,   cr.w_u   - c.w_u);
                c.sx_v   = minmod_branch(c.w_v   - cl.w_v,   cr.w_v   - c.w_v);
                c.sx_p   = minmod_branch(c.w_p   - cl.w_p,   cr.w_p   - c.w_p);
            }
        }
    }

    for (int i = NG; i < NG + dom.nx_loc; ++i) {
        for (int j = 1; j < dom.ny_tot - 1; ++j) {
            Cell& c = grid[j * nx_tot + i];
            if (c.solid) {
                c.sy_rho = c.sy_u = c.sy_v = c.sy_p = 0.0;
                continue;
            }
            const Cell& cb = grid[(j - 1) * nx_tot + i];
            const Cell& ct = grid[(j + 1) * nx_tot + i];
            if (cb.solid || ct.solid) {
                c.sy_rho = c.sy_u = c.sy_v = c.sy_p = 0.0;
            } else {
                c.sy_rho = minmod_branch(c.w_rho - cb.w_rho, ct.w_rho - c.w_rho);
                c.sy_u   = minmod_branch(c.w_u   - cb.w_u,   ct.w_u   - c.w_u);
                c.sy_v   = minmod_branch(c.w_v   - cb.w_v,   ct.w_v   - c.w_v);
                c.sy_p   = minmod_branch(c.w_p   - cb.w_p,   ct.w_p   - c.w_p);
            }
        }
    }
}

__attribute__((noinline))
void compute_flux(const CartDomain& dom, std::vector<Cell>& grid) {
    const int nx_tot = dom.nx_tot;

    // X-faces: stored in fx of cell (i, j) for face (i - 1/2, j)
    for (int i = NG; i <= NG + dom.nx_loc; ++i) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            const Cell& cL = grid[j * nx_tot + (i - 1)];
            const Cell& cR = grid[j * nx_tot + i];
            Cell& fcell = grid[j * nx_tot + i];
            if (cL.solid && cR.solid) {
                fcell.fx_rho = fcell.fx_rhou = fcell.fx_rhov = fcell.fx_E = 0.0;
            } else if (!cL.solid && cR.solid) {
                // Vertical step wall: reflect left state
                double rhoL = cL.w_rho, uL = cL.w_u, vL = cL.w_v, pL = cL.w_p;
                hllc_flux_branch(rhoL, uL, vL, pL, rhoL, -uL, vL, pL,
                                 fcell.fx_rho, fcell.fx_rhou, fcell.fx_rhov, fcell.fx_E);
            } else {
                double rhoL = cL.w_rho + 0.5 * cL.sx_rho;
                double uL   = cL.w_u   + 0.5 * cL.sx_u;
                double vL   = cL.w_v   + 0.5 * cL.sx_v;
                double pL   = std::max(1e-12, cL.w_p + 0.5 * cL.sx_p);
                double rhoR = cR.w_rho - 0.5 * cR.sx_rho;
                double uR   = cR.w_u   - 0.5 * cR.sx_u;
                double vR   = cR.w_v   - 0.5 * cR.sx_v;
                double pR   = std::max(1e-12, cR.w_p - 0.5 * cR.sx_p);
                hllc_flux_branch(rhoL, uL, vL, pL, rhoR, uR, vR, pR,
                                 fcell.fx_rho, fcell.fx_rhou, fcell.fx_rhov, fcell.fx_E);
            }
        }
    }

    // Y-faces: stored in fy of cell (i, j) for face (i, j - 1/2)
    for (int i = NG; i < NG + dom.nx_loc; ++i) {
        for (int j = NG; j <= NG + dom.ny_loc; ++j) {
            const Cell& cB = grid[(j - 1) * nx_tot + i];
            const Cell& cT = grid[j * nx_tot + i];
            Cell& fcell = grid[j * nx_tot + i];
            if (cB.solid && cT.solid) {
                fcell.fy_rho = fcell.fy_rhou = fcell.fy_rhov = fcell.fy_E = 0.0;
            } else if (cB.solid && !cT.solid) {
                // Horizontal step top wall: reflect right/top state
                double rhoT = cT.w_rho, uT = cT.w_u, vT = cT.w_v, pT = cT.w_p;
                double f_rho, f_vn, f_vt, f_E;
                hllc_flux_branch(rhoT, -vT, uT, pT, rhoT, vT, uT, pT,
                                 f_rho, f_vn, f_vt, f_E);
                fcell.fy_rho  = f_rho;
                fcell.fy_rhou = f_vt;
                fcell.fy_rhov = f_vn;
                fcell.fy_E    = f_E;
            } else {
                double rhoB = cB.w_rho + 0.5 * cB.sy_rho;
                double uB   = cB.w_u   + 0.5 * cB.sy_u;
                double vB   = cB.w_v   + 0.5 * cB.sy_v;
                double pB   = std::max(1e-12, cB.w_p + 0.5 * cB.sy_p);
                double rhoT = cT.w_rho - 0.5 * cT.sy_rho;
                double uT   = cT.w_u   - 0.5 * cT.sy_u;
                double vT   = cT.w_v   - 0.5 * cT.sy_v;
                double pT   = std::max(1e-12, cT.w_p - 0.5 * cT.sy_p);
                double f_rho, f_vn, f_vt, f_E;
                hllc_flux_branch(rhoB, vB, uB, pB, rhoT, vT, uT, pT,
                                 f_rho, f_vn, f_vt, f_E);
                fcell.fy_rho  = f_rho;
                fcell.fy_rhou = f_vt;
                fcell.fy_rhov = f_vn;
                fcell.fy_E    = f_E;
            }
        }
    }
}

__attribute__((noinline))
void update_state(const CartDomain& dom, std::vector<Cell>& grid, double dt, int stage) {
    const int nx_tot = dom.nx_tot;
    const double dtdx = dt / dom.dx;
    const double dtdy = dt / dom.dy;

    for (int i = NG; i < NG + dom.nx_loc; ++i) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            Cell& c = grid[j * nx_tot + i];
            if (c.solid) continue;
            const Cell& fx_r = grid[j * nx_tot + (i + 1)];
            const Cell& fy_t = grid[(j + 1) * nx_tot + i];

            double d_rho  = -dtdx * (fx_r.fx_rho  - c.fx_rho)  - dtdy * (fy_t.fy_rho  - c.fy_rho);
            double d_rhou = -dtdx * (fx_r.fx_rhou - c.fx_rhou) - dtdy * (fy_t.fy_rhou - c.fy_rhou);
            double d_rhov = -dtdx * (fx_r.fx_rhov - c.fx_rhov) - dtdy * (fy_t.fy_rhov - c.fy_rhov);
            double d_E    = -dtdx * (fx_r.fx_E    - c.fx_E)    - dtdy * (fy_t.fy_E    - c.fy_E);

            if (stage == 0) {
                c.rho  = c.rho0  + d_rho;
                c.rhou = c.rhou0 + d_rhou;
                c.rhov = c.rhov0 + d_rhov;
                c.E    = c.E0    + d_E;
            } else {
                c.rho  = 0.5 * c.rho0  + 0.5 * (c.rho  + d_rho);
                c.rhou = 0.5 * c.rhou0 + 0.5 * (c.rhou + d_rhou);
                c.rhov = 0.5 * c.rhov0 + 0.5 * (c.rhov + d_rhov);
                c.E    = 0.5 * c.E0    + 0.5 * (c.E    + d_E);
            }
        }
    }
}

__attribute__((noinline))
double compute_dt_and_barrier(const CartDomain& dom, const std::vector<Cell>& grid, double cfl, double& allreduce_s) {
    const int nx_tot = dom.nx_tot;
    double dt_loc = 1e30;
    double mass_loc = 0.0;
    for (int i = NG; i < NG + dom.nx_loc; ++i) {
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            const Cell& c = grid[j * nx_tot + i];
            if (c.solid) continue;
            double inv_rho = 1.0 / c.rho;
            double u = c.rhou * inv_rho;
            double v = c.rhov * inv_rho;
            double p = std::max(1e-12, GM1 * (c.E - 0.5 * c.rho * (std::pow(u, 2.0) + std::pow(v, 2.0))));
            double cs = std::pow(GAMMA * p * inv_rho, 0.5);
            double rate = (std::fabs(u) + cs) / dom.dx + (std::fabs(v) + cs) / dom.dy;
            dt_loc = std::min(dt_loc, cfl / rate);
            mass_loc += c.rho;
        }
    }
    double t0 = MPI_Wtime();
    double dt_glob = 0.0;
    MPI_Allreduce(&dt_loc, &dt_glob, 1, MPI_DOUBLE, MPI_MIN, dom.cart_comm);
    // Redundant per-step global diagnostic barrier typical of unoptimized codes
    double mass_glob = 0.0;
    MPI_Allreduce(&mass_loc, &mass_glob, 1, MPI_DOUBLE, MPI_SUM, dom.cart_comm);
    MPI_Barrier(dom.cart_comm);
    allreduce_s += (MPI_Wtime() - t0);
    return dt_glob;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    SimConfig cfg;
    cfg.version = "v0_baseline";
    parse_args(argc, argv, cfg);

    CartDomain dom = init_cart_domain(MPI_COMM_WORLD, cfg);
    const int nx_tot = dom.nx_tot;
    const int ny_tot = dom.ny_tot;

    std::vector<Cell> grid(static_cast<size_t>(nx_tot) * ny_tot);

    for (int j = 0; j < ny_tot; ++j) {
        for (int i = 0; i < nx_tot; ++i) {
            Cell& c = grid[j * nx_tot + i];
            c.solid = dom.is_solid_local(i, j) ? 1 : 0;
            if (c.solid) {
                c.rho = RHO_SOLID; c.rhou = 0.0; c.rhov = 0.0; c.E = E_SOLID;
            } else {
                c.rho = RHO_INF; c.rhou = RHO_INF * U_INF; c.rhov = 0.0; c.E = E_INF;
            }
            c.rho0 = c.rho; c.rhou0 = c.rhou; c.rhov0 = c.rhov; c.E0 = c.E;
            c.w_rho = c.rho; c.w_u = c.rhou / c.rho; c.w_v = 0.0; c.w_p = P_INF;
            c.sx_rho = c.sx_u = c.sx_v = c.sx_p = 0.0;
            c.sy_rho = c.sy_u = c.sy_v = c.sy_p = 0.0;
            c.fx_rho = c.fx_rhou = c.fx_rhov = c.fx_E = 0.0;
            c.fy_rho = c.fy_rhou = c.fy_rhov = c.fy_E = 0.0;
        }
    }

    MPI_Barrier(dom.cart_comm);
    TimingMetrics tm;
    double t_start = MPI_Wtime();
    double t_curr = 0.0;
    int step = 0;

    while (true) {
        if (cfg.steps > 0 && step >= cfg.steps) break;
        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr >= cfg.t_end) break;

        double dt = compute_dt_and_barrier(dom, grid, cfg.cfl, tm.allreduce_s);
        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr + dt > cfg.t_end) {
            dt = cfg.t_end - t_curr;
        }

        // Save U^0
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            for (int j = NG; j < NG + dom.ny_loc; ++j) {
                Cell& c = grid[j * nx_tot + i];
                c.rho0 = c.rho; c.rhou0 = c.rhou; c.rhov0 = c.rhov; c.E0 = c.E;
            }
        }

        for (int stage = 0; stage < 2; ++stage) {
            double t0 = MPI_Wtime();
            exchange_halo_blocking(dom, grid);
            double t1 = MPI_Wtime();
            compute_primitives(dom, grid);
            reconstruct_muscl(dom, grid);
            double t2 = MPI_Wtime();
            compute_flux(dom, grid);
            double t3 = MPI_Wtime();
            update_state(dom, grid, dt, stage);
            double t4 = MPI_Wtime();

            tm.halo_s   += (t1 - t0);
            tm.recon_s  += (t2 - t1);
            tm.flux_s   += (t3 - t2);
            tm.update_s += (t4 - t3);
        }

        t_curr += dt;
        ++step;
    }

    MPI_Barrier(dom.cart_comm);
    tm.total_wall_s = MPI_Wtime() - t_start;

    // Diagnostics & optional snapshot
    FieldDiagnostics loc, glob;
    std::vector<double> snap_rho, snap_u, snap_v, snap_p;
    bool do_snap = !cfg.snapshot_path.empty();
    if (do_snap) {
        size_t nloc = static_cast<size_t>(dom.nx_loc) * dom.ny_loc;
        snap_rho.resize(nloc); snap_u.resize(nloc); snap_v.resize(nloc); snap_p.resize(nloc);
    }

    for (int j = 0; j < dom.ny_loc; ++j) {
        int jj = NG + j;
        for (int i = 0; i < dom.nx_loc; ++i) {
            int ii = NG + i;
            const Cell& c = grid[jj * nx_tot + ii];
            double inv_r = 1.0 / c.rho;
            double u = c.rhou * inv_r;
            double v = c.rhov * inv_r;
            double p = GM1 * (c.E - 0.5 * c.rho * (u * u + v * v));
            if (do_snap) {
                size_t idx = static_cast<size_t>(j) * dom.nx_loc + i;
                snap_rho[idx] = c.rho; snap_u[idx] = u; snap_v[idx] = v; snap_p[idx] = p;
            }
            if (!c.solid) {
                double cs = std::sqrt(GAMMA * p * inv_r);
                double mach = std::sqrt(u * u + v * v) / cs;
                loc.mass   += c.rho;
                loc.momx   += c.rhou;
                loc.momy   += c.rhov;
                loc.energy += c.E;
                loc.l2_rho += c.rho * c.rho;
                loc.l2_u   += u * u;
                loc.l2_v   += v * v;
                loc.l2_p   += p * p;
                loc.min_p    = std::min(loc.min_p, p);
                loc.max_rho  = std::max(loc.max_rho, c.rho);
                loc.max_mach = std::max(loc.max_mach, mach);
            }
        }
    }

    reduce_diagnostics(dom, loc, glob);
    int nt = 1;
    print_summary(dom, cfg, nt, step, t_curr, tm, glob);
    if (do_snap) {
        write_snapshot_mpi(dom, cfg.snapshot_path, t_curr, snap_rho, snap_u, snap_v, snap_p);
    }

    MPI_Comm_free(&dom.cart_comm);
    MPI_Finalize();
    return 0;
}
