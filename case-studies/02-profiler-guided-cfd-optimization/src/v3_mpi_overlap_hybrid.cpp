#include "common/aero_common.hpp"
#include <omp.h>
#include <algorithm>
#include <cstdint>

namespace {

using namespace aero;

struct HybridFields {
    int nx_tot = 0, ny_tot = 0, stride = 0;
    int max_threads = 1;
    size_t row_buf_stride = 0;

    AlignedBuffer<double> rho, rhou, rhov, E;
    AlignedBuffer<double> rho0, rhou0, rhov0, E0;
    AlignedBuffer<double> w_rho, w_u, w_v, w_p;
    AlignedBuffer<double> sx_rho, sx_u, sx_v, sx_p;
    AlignedBuffer<double> sy_rho, sy_u, sy_v, sy_p;

    // Per-thread L1-resident row buffers (padded to avoid false sharing)
    AlignedBuffer<double> fx_r, fx_ru, fx_rv, fx_e;
    AlignedBuffer<double> fy_b0_r, fy_b0_ru, fy_b0_rv, fy_b0_e;
    AlignedBuffer<double> fy_b1_r, fy_b1_ru, fy_b1_rv, fy_b1_e;
    AlignedBuffer<double> dt_row;

    // Persistent MPI halo buffers
    AlignedBuffer<double> send_l, recv_l, send_r, recv_r;
    AlignedBuffer<double> send_b, recv_b, send_t, recv_t;

    void allocate(const CartDomain& dom) {
        nx_tot = dom.nx_tot;
        ny_tot = dom.ny_tot;
        stride = ((nx_tot + 7) / 8) * 8;
        size_t n = static_cast<size_t>(stride) * ny_tot;

        rho.allocate(n);    rhou.allocate(n);    rhov.allocate(n);    E.allocate(n);
        rho0.allocate(n);   rhou0.allocate(n);   rhov0.allocate(n);   E0.allocate(n);
        w_rho.allocate(n);  w_u.allocate(n);     w_v.allocate(n);     w_p.allocate(n);
        sx_rho.allocate(n); sx_u.allocate(n);    sx_v.allocate(n);    sx_p.allocate(n);
        sy_rho.allocate(n); sy_u.allocate(n);    sy_v.allocate(n);    sy_p.allocate(n);

        max_threads = std::max(1, omp_get_max_threads());
        row_buf_stride = static_cast<size_t>(stride) + 16; // +16 doubles cache-line guard
        size_t tbuf = static_cast<size_t>(max_threads) * row_buf_stride;

        fx_r.allocate(tbuf);    fx_ru.allocate(tbuf);    fx_rv.allocate(tbuf);    fx_e.allocate(tbuf);
        fy_b0_r.allocate(tbuf); fy_b0_ru.allocate(tbuf); fy_b0_rv.allocate(tbuf); fy_b0_e.allocate(tbuf);
        fy_b1_r.allocate(tbuf); fy_b1_ru.allocate(tbuf); fy_b1_rv.allocate(tbuf); fy_b1_e.allocate(tbuf);
        dt_row.allocate(tbuf);

        size_t x_cnt = static_cast<size_t>(4) * NG * dom.ny_loc;
        size_t y_cnt = static_cast<size_t>(4) * dom.nx_loc * NG;
        send_l.allocate(x_cnt); recv_l.allocate(x_cnt);
        send_r.allocate(x_cnt); recv_r.allocate(x_cnt);
        send_b.allocate(y_cnt); recv_b.allocate(y_cnt);
        send_t.allocate(y_cnt); recv_t.allocate(y_cnt);

        // NUMA first-touch initialization matching compute loop row decomposition
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny_tot; ++j) {
            int row = j * stride;
            for (int i = 0; i < stride; ++i) {
                int id = row + i;
                bool is_sol = (i < nx_tot) ? dom.is_solid_local(i, j) : false;
                if (is_sol) {
                    rho[id] = RHO_SOLID; rhou[id] = 0.0; rhov[id] = 0.0; E[id] = E_SOLID;
                } else {
                    rho[id] = RHO_INF; rhou[id] = RHO_INF * U_INF; rhov[id] = 0.0; E[id] = E_INF;
                }
                rho0[id] = rho[id]; rhou0[id] = rhou[id]; rhov0[id] = rhov[id]; E0[id] = E[id];
                w_rho[id] = rho[id]; w_u[id] = rhou[id] / rho[id]; w_v[id] = 0.0; w_p[id] = P_INF;
                sx_rho[id] = sx_u[id] = sx_v[id] = sx_p[id] = 0.0;
                sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
            }
        }
    }
};

#pragma omp declare simd
inline double minmod_branchless(double a, double b) {
    double mag = (a > 0.0) ? std::fmin(a, b) : std::fmax(a, b);
    return (a * b > 0.0) ? mag : 0.0;
}

#pragma omp declare simd
inline void hllc_flux_branchless(
    double rhoL, double unL, double utL, double pL,
    double rhoR, double unR, double utR, double pR,
    double& f_rho, double& f_un, double& f_ut, double& f_E
) {
    double inv_rL = 1.0 / rhoL;
    double inv_rR = 1.0 / rhoR;
    double cL = std::sqrt(GAMMA * pL * inv_rL);
    double cR = std::sqrt(GAMMA * pR * inv_rR);
    double EL = pL * INV_GM1 + 0.5 * rhoL * (unL * unL + utL * utL);
    double ER = pR * INV_GM1 + 0.5 * rhoR * (unR * unR + utR * utR);

    double wL = std::sqrt(rhoL);
    double wR = std::sqrt(rhoR);
    double inv_w = 1.0 / (wL + wR);

    double HL = (EL + pL) * inv_rL;
    double HR = (ER + pR) * inv_rR;
    double u_hat = (wL * unL + wR * unR) * inv_w;
    double t_hat = (wL * utL + wR * utR) * inv_w;
    double H_hat = (wL * HL + wR * HR) * inv_w;
    double c2_hat = std::fmax(1e-12, GM1 * (H_hat - 0.5 * (u_hat * u_hat + t_hat * t_hat)));
    double c_hat = std::sqrt(c2_hat);

    double SL = std::fmin(unL - cL, u_hat - c_hat);
    double SR = std::max(unR + cR, u_hat + c_hat);

    double denom = rhoL * (SL - unL) - rhoR * (SR - unR);
    double S_star = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom;

    double fL_r = rhoL * unL;
    double fL_u = fL_r * unL + pL;
    double fL_t = fL_r * utL;
    double fL_E = (EL + pL) * unL;

    double fR_r = rhoR * unR;
    double fR_u = fR_r * unR + pR;
    double fR_t = fR_r * utR;
    double fR_E = (ER + pR) * unR;

    double dL = SL - S_star;
    double inv_dL = (std::fabs(dL) > 1e-30) ? (1.0 / dL) : 0.0;
    double p_sL   = pL + rhoL * (SL - unL) * (S_star - unL);
    double rho_sL = rhoL * (SL - unL) * inv_dL;
    double E_sL   = ((SL - unL) * EL - pL * unL + p_sL * S_star) * inv_dL;
    double fLs_r  = fL_r + SL * (rho_sL - rhoL);
    double fLs_u  = fL_u + SL * (rho_sL * S_star - fL_r);
    double fLs_t  = fL_t + SL * (rho_sL * utL - rhoL * utL);
    double fLs_E  = fL_E + SL * (E_sL - EL);

    double dR = SR - S_star;
    double inv_dR = (std::fabs(dR) > 1e-30) ? (1.0 / dR) : 0.0;
    double p_sR   = pR + rhoR * (SR - unR) * (S_star - unR);
    double rho_sR = rhoR * (SR - unR) * inv_dR;
    double E_sR   = ((SR - unR) * ER - pR * unR + p_sR * S_star) * inv_dR;
    double fRs_r  = fR_r + SR * (rho_sR - rhoR);
    double fRs_u  = fR_u + SR * (rho_sR * S_star - fR_r);
    double fRs_t  = fR_t + SR * (rho_sR * utR - rhoR * utR);
    double fRs_E  = fR_E + SR * (E_sR - ER);

    bool c_SL = (SL >= 0.0);
    bool c_Ss = (S_star >= 0.0);
    bool c_SR = (SR >= 0.0);

    double l_r = c_SL ? fL_r : fLs_r;
    double l_u = c_SL ? fL_u : fLs_u;
    double l_t = c_SL ? fL_t : fLs_t;
    double l_E = c_SL ? fL_E : fLs_E;

    double r_r = c_SR ? fRs_r : fR_r;
    double r_u = c_SR ? fRs_u : fR_u;
    double r_t = c_SR ? fRs_t : fR_t;
    double r_E = c_SR ? fRs_E : fR_E;

    f_rho = c_Ss ? l_r : r_r;
    f_un  = c_Ss ? l_u : r_u;
    f_ut  = c_Ss ? l_t : r_t;
    f_E   = c_Ss ? l_E : r_E;
}

__attribute__((noinline))
void start_halo_exchange_nonblocking(
    const CartDomain& dom,
    HybridFields& f,
    MPI_Request reqs[8],
    int& nreq
) {
    const int s = f.stride;
    const int x_cnt = 4 * NG * dom.ny_loc;
    const int y_cnt = 4 * dom.nx_loc * NG;
    const double* __restrict__ rho  = f.rho.data();
    const double* __restrict__ rhou = f.rhou.data();
    const double* __restrict__ rhov = f.rhov.data();
    const double* __restrict__ E    = f.E.data();

    nreq = 0;
    if (dom.nbr_left != MPI_PROC_NULL) {
        MPI_Irecv(f.recv_l.data(), x_cnt, MPI_DOUBLE, dom.nbr_left, 10, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_right != MPI_PROC_NULL) {
        MPI_Irecv(f.recv_r.data(), x_cnt, MPI_DOUBLE, dom.nbr_right, 11, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_bottom != MPI_PROC_NULL) {
        MPI_Irecv(f.recv_b.data(), y_cnt, MPI_DOUBLE, dom.nbr_bottom, 12, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_top != MPI_PROC_NULL) {
        MPI_Irecv(f.recv_t.data(), y_cnt, MPI_DOUBLE, dom.nbr_top, 13, dom.cart_comm, &reqs[nreq++]);
    }

    if (dom.nbr_left != MPI_PROC_NULL || dom.nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int row = (NG + j) * s;
            for (int g = 0; g < NG; ++g) {
                int idx = 4 * (j * NG + g);
                f.send_l[idx + 0] = rho[row + NG + g];
                f.send_l[idx + 1] = rhou[row + NG + g];
                f.send_l[idx + 2] = rhov[row + NG + g];
                f.send_l[idx + 3] = E[row + NG + g];

                int ir = NG + dom.nx_loc - NG + g;
                f.send_r[idx + 0] = rho[row + ir];
                f.send_r[idx + 1] = rhou[row + ir];
                f.send_r[idx + 2] = rhov[row + ir];
                f.send_r[idx + 3] = E[row + ir];
            }
        }
    }
    if (dom.nbr_bottom != MPI_PROC_NULL || dom.nbr_top != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            int rb = (NG + g) * s;
            int rt = (NG + dom.ny_loc - NG + g) * s;
            for (int i = 0; i < dom.nx_loc; ++i) {
                int idx = 4 * (g * dom.nx_loc + i);
                int ii = NG + i;
                f.send_b[idx + 0] = rho[rb + ii];  f.send_b[idx + 1] = rhou[rb + ii];
                f.send_b[idx + 2] = rhov[rb + ii]; f.send_b[idx + 3] = E[rb + ii];
                f.send_t[idx + 0] = rho[rt + ii];  f.send_t[idx + 1] = rhou[rt + ii];
                f.send_t[idx + 2] = rhov[rt + ii]; f.send_t[idx + 3] = E[rt + ii];
            }
        }
    }

    if (dom.nbr_right != MPI_PROC_NULL) {
        MPI_Isend(f.send_r.data(), x_cnt, MPI_DOUBLE, dom.nbr_right, 10, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_left != MPI_PROC_NULL) {
        MPI_Isend(f.send_l.data(), x_cnt, MPI_DOUBLE, dom.nbr_left, 11, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_top != MPI_PROC_NULL) {
        MPI_Isend(f.send_t.data(), y_cnt, MPI_DOUBLE, dom.nbr_top, 12, dom.cart_comm, &reqs[nreq++]);
    }
    if (dom.nbr_bottom != MPI_PROC_NULL) {
        MPI_Isend(f.send_b.data(), y_cnt, MPI_DOUBLE, dom.nbr_bottom, 13, dom.cart_comm, &reqs[nreq++]);
    }
}

__attribute__((noinline))
void finish_halo_exchange(
    const CartDomain& dom,
    HybridFields& f,
    MPI_Request reqs[8],
    int nreq
) {
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }

    const int s = f.stride;
    double* __restrict__ rho  = f.rho.data();
    double* __restrict__ rhou = f.rhou.data();
    double* __restrict__ rhov = f.rhov.data();
    double* __restrict__ E    = f.E.data();

    if (dom.nbr_left != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int row = (NG + j) * s;
            for (int g = 0; g < NG; ++g) {
                int idx = 4 * (j * NG + g);
                rho[row + g]  = f.recv_l[idx + 0];
                rhou[row + g] = f.recv_l[idx + 1];
                rhov[row + g] = f.recv_l[idx + 2];
                E[row + g]    = f.recv_l[idx + 3];
            }
        }
    }
    if (dom.nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int row = (NG + j) * s;
            for (int g = 0; g < NG; ++g) {
                int idx = 4 * (j * NG + g);
                int dst = row + NG + dom.nx_loc + g;
                rho[dst]  = f.recv_r[idx + 0];
                rhou[dst] = f.recv_r[idx + 1];
                rhov[dst] = f.recv_r[idx + 2];
                E[dst]    = f.recv_r[idx + 3];
            }
        }
    }
    if (dom.nbr_bottom != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            int row = g * s;
            for (int i = 0; i < dom.nx_loc; ++i) {
                int idx = 4 * (g * dom.nx_loc + i);
                int ii = NG + i;
                rho[row + ii]  = f.recv_b[idx + 0];
                rhou[row + ii] = f.recv_b[idx + 1];
                rhov[row + ii] = f.recv_b[idx + 2];
                E[row + ii]    = f.recv_b[idx + 3];
            }
        }
    }
    if (dom.nbr_top != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            int row = (NG + dom.ny_loc + g) * s;
            for (int i = 0; i < dom.nx_loc; ++i) {
                int idx = 4 * (g * dom.nx_loc + i);
                int ii = NG + i;
                rho[row + ii]  = f.recv_t[idx + 0];
                rhou[row + ii] = f.recv_t[idx + 1];
                rhov[row + ii] = f.recv_t[idx + 2];
                E[row + ii]    = f.recv_t[idx + 3];
            }
        }
    }

    apply_physical_bcs_soa(dom, s, rho, rhou, rhov, E);
}

inline void compute_primitives_box(
    const HybridFields& f_const,
    HybridFields& f,
    int j_beg, int j_end, int i_beg, int i_end
) {
    const int s = f.stride;
    const double* __restrict__ rho  = f_const.rho.data();
    const double* __restrict__ rhou = f_const.rhou.data();
    const double* __restrict__ rhov = f_const.rhov.data();
    const double* __restrict__ E    = f_const.E.data();
    double* __restrict__ w_rho = f.w_rho.data();
    double* __restrict__ w_u   = f.w_u.data();
    double* __restrict__ w_v   = f.w_v.data();
    double* __restrict__ w_p   = f.w_p.data();

    for (int j = j_beg; j < j_end; ++j) {
        int row = j * s;
        #pragma omp simd
        for (int i = i_beg; i < i_end; ++i) {
            int id = row + i;
            double r = rho[id];
            double inv_r = 1.0 / r;
            double u = rhou[id] * inv_r;
            double v = rhov[id] * inv_r;
            double p = GM1 * (E[id] - 0.5 * r * (u * u + v * v));
            w_rho[id] = r;
            w_u[id]   = u;
            w_v[id]   = v;
            w_p[id]   = std::fmax(1e-12, p);
        }
    }
}

inline void zero_step_slopes(const CartDomain& dom, HybridFields& f, int j_beg, int j_end, int i_beg, int i_end, bool do_x, bool do_y) {
    const int s = f.stride;
    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
    const int j_step_loc = NG + (dom.step_j_glob - dom.j0);

    if (do_x) {
        double* sx_rho = f.sx_rho.data();
        double* sx_u   = f.sx_u.data();
        double* sx_v   = f.sx_v.data();
        double* sx_p   = f.sx_p.data();
        int j0 = std::max(j_beg, NG);
        int j1 = std::min(j_end, std::min(NG + dom.ny_loc, j_step_loc));
        for (int j = j0; j < j1; ++j) {
            int row = j * s;
            int is0 = std::max(i_beg, i_step_loc - 1);
            for (int i = is0; i < i_end; ++i) {
                int id = row + i;
                sx_rho[id] = sx_u[id] = sx_v[id] = sx_p[id] = 0.0;
            }
        }
    }
    if (do_y) {
        double* sy_rho = f.sy_rho.data();
        double* sy_u   = f.sy_u.data();
        double* sy_v   = f.sy_v.data();
        double* sy_p   = f.sy_p.data();
        int i0 = std::max(i_beg, i_step_loc);
        if (i0 < i_end) {
            if (j_step_loc >= j_beg && j_step_loc < j_end) {
                int row = j_step_loc * s;
                for (int i = i0; i < i_end; ++i) {
                    int id = row + i;
                    sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
                }
            }
            int j1 = std::min(j_end, j_step_loc);
            for (int j = j_beg; j < j1; ++j) {
                int row = j * s;
                for (int i = i0; i < i_end; ++i) {
                    int id = row + i;
                    sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
                }
            }
        }
    }
}

inline void compute_yflux_slice(
    const CartDomain& dom,
    const HybridFields& f,
    int j, int i_beg, int i_end,
    double* __restrict__ fy_r,
    double* __restrict__ fy_ru,
    double* __restrict__ fy_rv,
    double* __restrict__ fy_e
) {
    const int s = f.stride;
    const int rowT = j * s;
    const int rowB = (j - 1) * s;

    const double* __restrict__ w_rho  = f.w_rho.data();
    const double* __restrict__ w_u    = f.w_u.data();
    const double* __restrict__ w_v    = f.w_v.data();
    const double* __restrict__ w_p    = f.w_p.data();
    const double* __restrict__ sy_rho = f.sy_rho.data();
    const double* __restrict__ sy_u   = f.sy_u.data();
    const double* __restrict__ sy_v   = f.sy_v.data();
    const double* __restrict__ sy_p   = f.sy_p.data();

    #pragma omp simd
    for (int i = i_beg; i < i_end; ++i) {
        int idB = rowB + i;
        int idT = rowT + i;
        double rB = w_rho[idB] + 0.5 * sy_rho[idB];
        double uB = w_u[idB]   + 0.5 * sy_u[idB];
        double vB = w_v[idB]   + 0.5 * sy_v[idB];
        double pB = std::fmax(1e-12, w_p[idB] + 0.5 * sy_p[idB]);

        double rT = w_rho[idT] - 0.5 * sy_rho[idT];
        double uT = w_u[idT]   - 0.5 * sy_u[idT];
        double vT = w_v[idT]   - 0.5 * sy_v[idT];
        double pT = std::fmax(1e-12, w_p[idT] - 0.5 * sy_p[idT]);

        double fr, fvn, fvt, fe;
        hllc_flux_branchless(rB, vB, uB, pB, rT, vT, uT, pT, fr, fvn, fvt, fe);
        fy_r[i]  = fr;
        fy_ru[i] = fvt;
        fy_rv[i] = fvn;
        fy_e[i]  = fe;
    }

    const int jg = dom.j0 + (j - NG);
    if (jg == dom.step_j_glob) {
        const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
        const int i_start = std::max(i_beg, i_step_loc);
        for (int i = i_start; i < i_end; ++i) {
            int idT = rowT + i;
            double rT = w_rho[idT], uT = w_u[idT], vT = w_v[idT], pT = w_p[idT];
            double fr, fvn, fvt, fe;
            hllc_flux_branchless(rT, -vT, uT, pT, rT, vT, uT, pT, fr, fvn, fvt, fe);
            fy_r[i]  = fr;
            fy_ru[i] = fvt;
            fy_rv[i] = fvn;
            fy_e[i]  = fe;
        }
    }
}

// Evaluates fused X/Y HLLC fluxes and updates cells in [j_beg, j_end) x [i_beg, i_end)
// Uses thread-private L1 row buffers and updates dt_next_loc in registers on stage == 1
inline void fused_box_thread(
    const CartDomain& dom,
    HybridFields& f,
    int tid,
    int j_beg, int j_end,
    int i_beg, int i_end,
    double dt, double cfl, int stage,
    double& dt_next_loc
) {
    if (j_beg >= j_end || i_beg >= i_end) return;

    const int s = f.stride;
    const double dtdx = dt / dom.dx;
    const double dtdy = dt / dom.dy;
    const double inv_dx = 1.0 / dom.dx;
    const double inv_dy = 1.0 / dom.dy;

    const double* __restrict__ w_rho  = f.w_rho.data();
    const double* __restrict__ w_u    = f.w_u.data();
    const double* __restrict__ w_v    = f.w_v.data();
    const double* __restrict__ w_p    = f.w_p.data();
    const double* __restrict__ sx_rho = f.sx_rho.data();
    const double* __restrict__ sx_u   = f.sx_u.data();
    const double* __restrict__ sx_v   = f.sx_v.data();
    const double* __restrict__ sx_p   = f.sx_p.data();

    double* __restrict__ rho  = f.rho.data();
    double* __restrict__ rhou = f.rhou.data();
    double* __restrict__ rhov = f.rhov.data();
    double* __restrict__ E    = f.E.data();
    const double* __restrict__ rho0  = f.rho0.data();
    const double* __restrict__ rhou0 = f.rhou0.data();
    const double* __restrict__ rhov0 = f.rhov0.data();
    const double* __restrict__ E0    = f.E0.data();

    const size_t toff = static_cast<size_t>(tid) * f.row_buf_stride;
    double* __restrict__ fx_r  = f.fx_r.data()  + toff;
    double* __restrict__ fx_ru = f.fx_ru.data() + toff;
    double* __restrict__ fx_rv = f.fx_rv.data() + toff;
    double* __restrict__ fx_e  = f.fx_e.data()  + toff;

    double* fy_prev_r  = f.fy_b0_r.data()  + toff;
    double* fy_prev_ru = f.fy_b0_ru.data() + toff;
    double* fy_prev_rv = f.fy_b0_rv.data() + toff;
    double* fy_prev_e  = f.fy_b0_e.data()  + toff;

    double* fy_curr_r  = f.fy_b1_r.data()  + toff;
    double* fy_curr_ru = f.fy_b1_ru.data() + toff;
    double* fy_curr_rv = f.fy_b1_rv.data() + toff;
    double* fy_curr_e  = f.fy_b1_e.data()  + toff;
    double* __restrict__ dt_row = f.dt_row.data() + toff;

    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
    const bool has_vwall = (i_step_loc >= i_beg && i_step_loc <= i_end);

    compute_yflux_slice(dom, f, j_beg, i_beg, i_end, fy_prev_r, fy_prev_ru, fy_prev_rv, fy_prev_e);

    for (int j = j_beg; j < j_end; ++j) {
        const int row = j * s;
        const int jg  = dom.j0 + (j - NG);

        #pragma omp simd
        for (int i = i_beg; i <= i_end; ++i) {
            int idR = row + i;
            int idL = idR - 1;
            double rL = w_rho[idL] + 0.5 * sx_rho[idL];
            double uL = w_u[idL]   + 0.5 * sx_u[idL];
            double vL = w_v[idL]   + 0.5 * sx_v[idL];
            double pL = std::fmax(1e-12, w_p[idL] + 0.5 * sx_p[idL]);

            double rR = w_rho[idR] - 0.5 * sx_rho[idR];
            double uR = w_u[idR]   - 0.5 * sx_u[idR];
            double vR = w_v[idR]   - 0.5 * sx_v[idR];
            double pR = std::fmax(1e-12, w_p[idR] - 0.5 * sx_p[idR]);

            hllc_flux_branchless(rL, uL, vL, pL, rR, uR, vR, pR,
                                 fx_r[i], fx_ru[i], fx_rv[i], fx_e[i]);
        }

        if (has_vwall && jg < dom.step_j_glob) {
            int idL = row + i_step_loc - 1;
            double rL = w_rho[idL], uL = w_u[idL], vL = w_v[idL], pL = w_p[idL];
            hllc_flux_branchless(rL, uL, vL, pL, rL, -uL, vL, pL,
                                 fx_r[i_step_loc], fx_ru[i_step_loc],
                                 fx_rv[i_step_loc], fx_e[i_step_loc]);
        }

        compute_yflux_slice(dom, f, j + 1, i_beg, i_end, fy_curr_r, fy_curr_ru, fy_curr_rv, fy_curr_e);

        int i_upd_end = (jg < dom.step_j_glob) ? std::min(i_end, i_step_loc) : i_end;
        if (stage == 0) {
            #pragma omp simd
            for (int i = i_beg; i < i_upd_end; ++i) {
                int id = row + i;
                rho[id]  = rho0[id]  - dtdx * (fx_r[i + 1]  - fx_r[i])  - dtdy * (fy_curr_r[i]  - fy_prev_r[i]);
                rhou[id] = rhou0[id] - dtdx * (fx_ru[i + 1] - fx_ru[i]) - dtdy * (fy_curr_ru[i] - fy_prev_ru[i]);
                rhov[id] = rhov0[id] - dtdx * (fx_rv[i + 1] - fx_rv[i]) - dtdy * (fy_curr_rv[i] - fy_prev_rv[i]);
                E[id]    = E0[id]    - dtdx * (fx_e[i + 1]  - fx_e[i])  - dtdy * (fy_curr_e[i]  - fy_prev_e[i]);
            }
        } else {
            #pragma omp simd
            for (int i = i_beg; i < i_upd_end; ++i) {
                int id = row + i;
                double nr  = rho[id]  - dtdx * (fx_r[i + 1]  - fx_r[i])  - dtdy * (fy_curr_r[i]  - fy_prev_r[i]);
                double nru = rhou[id] - dtdx * (fx_ru[i + 1] - fx_ru[i]) - dtdy * (fy_curr_ru[i] - fy_prev_ru[i]);
                double nrv = rhov[id] - dtdx * (fx_rv[i + 1] - fx_rv[i]) - dtdy * (fy_curr_rv[i] - fy_prev_rv[i]);
                double ne  = E[id]    - dtdx * (fx_e[i + 1]  - fx_e[i])  - dtdy * (fy_curr_e[i]  - fy_prev_e[i]);

                double fn_r  = 0.5 * rho0[id]  + 0.5 * nr;
                double fn_ru = 0.5 * rhou0[id] + 0.5 * nru;
                double fn_rv = 0.5 * rhov0[id] + 0.5 * nrv;
                double fn_e  = 0.5 * E0[id]    + 0.5 * ne;

                rho[id]  = fn_r;
                rhou[id] = fn_ru;
                rhov[id] = fn_rv;
                E[id]    = fn_e;

                double inv_r = 1.0 / fn_r;
                double u = fn_ru * inv_r;
                double v = fn_rv * inv_r;
                double p = std::fmax(1e-12, GM1 * (fn_e - 0.5 * fn_r * (u * u + v * v)));
                double cs = std::sqrt(GAMMA * p * inv_r);
                double rate = (std::fabs(u) + cs) * inv_dx + (std::fabs(v) + cs) * inv_dy;
                dt_row[i] = cfl / rate;
            }
            double row_min = dt_next_loc;
            for (int i = i_beg; i < i_upd_end; ++i) {
                if (dt_row[i] < row_min) row_min = dt_row[i];
            }
            dt_next_loc = row_min;
        }

        std::swap(fy_prev_r,  fy_curr_r);
        std::swap(fy_prev_ru, fy_curr_ru);
        std::swap(fy_prev_rv, fy_curr_rv);
        std::swap(fy_prev_e,  fy_curr_e);
    }
}

__attribute__((noinline))
void compute_interior_overlap(
    const CartDomain& dom,
    HybridFields& f,
    double dt, double cfl, int stage,
    double& dt_next_loc
) {
    const int s = f.stride;
    const int jb_core = NG + 2;
    const int je_core = NG + dom.ny_loc - 2;
    const int ib_core = NG + 2;
    const int ie_core = NG + dom.nx_loc - 2;

    double dt_min = dt_next_loc;

    #pragma omp parallel if(f.max_threads > 1) reduction(min:dt_min)
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();

        // 1) Interior primitives [NG .. NG+ny_loc) x [NG .. NG+nx_loc)
        #pragma omp for schedule(static)
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            compute_primitives_box(f, f, j, j + 1, NG, NG + dom.nx_loc);
        }

        // 2) Interior MUSCL slopes (using strictly interior W)
        const double* __restrict__ w_rho = f.w_rho.data();
        const double* __restrict__ w_u   = f.w_u.data();
        const double* __restrict__ w_v   = f.w_v.data();
        const double* __restrict__ w_p   = f.w_p.data();
        double* __restrict__ sx_rho = f.sx_rho.data();
        double* __restrict__ sx_u   = f.sx_u.data();
        double* __restrict__ sx_v   = f.sx_v.data();
        double* __restrict__ sx_p   = f.sx_p.data();
        double* __restrict__ sy_rho = f.sy_rho.data();
        double* __restrict__ sy_u   = f.sy_u.data();
        double* __restrict__ sy_v   = f.sy_v.data();
        double* __restrict__ sy_p   = f.sy_p.data();

        #pragma omp for schedule(static) nowait
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * s;
            #pragma omp simd
            for (int i = NG + 1; i < NG + dom.nx_loc - 1; ++i) {
                int id = row + i;
                sx_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - 1], w_rho[id + 1] - w_rho[id]);
                sx_u[id]   = minmod_branchless(w_u[id]   - w_u[id - 1],   w_u[id + 1]   - w_u[id]);
                sx_v[id]   = minmod_branchless(w_v[id]   - w_v[id - 1],   w_v[id + 1]   - w_v[id]);
                sx_p[id]   = minmod_branchless(w_p[id]   - w_p[id - 1],   w_p[id + 1]   - w_p[id]);
            }
        }

        #pragma omp for schedule(static)
        for (int j = NG + 1; j < NG + dom.ny_loc - 1; ++j) {
            int row = j * s;
            #pragma omp simd
            for (int i = NG; i < NG + dom.nx_loc; ++i) {
                int id = row + i;
                sy_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - s], w_rho[id + s] - w_rho[id]);
                sy_u[id]   = minmod_branchless(w_u[id]   - w_u[id - s],   w_u[id + s]   - w_u[id]);
                sy_v[id]   = minmod_branchless(w_v[id]   - w_v[id - s],   w_v[id + s]   - w_v[id]);
                sy_p[id]   = minmod_branchless(w_p[id]   - w_p[id - s],   w_p[id + s]   - w_p[id]);
            }
        }

        #pragma omp single
        {
            zero_step_slopes(dom, f, NG, NG + dom.ny_loc, NG + 1, NG + dom.nx_loc - 1, true, false);
            zero_step_slopes(dom, f, NG + 1, NG + dom.ny_loc - 1, NG, NG + dom.nx_loc, false, true);
        }

        // 3) Fused flux + update on interior core [jb_core, je_core) x [ib_core, ie_core)
        int ny_core = je_core - jb_core;
        int tj_beg = jb_core + (ny_core * tid) / nt;
        int tj_end = jb_core + (ny_core * (tid + 1)) / nt;
        double thr_dt = 1e30;
        fused_box_thread(dom, f, tid, tj_beg, tj_end, ib_core, ie_core, dt, cfl, stage, thr_dt);
        if (thr_dt < dt_min) dt_min = thr_dt;
    }

    dt_next_loc = dt_min;
}

__attribute__((noinline))
void compute_boundary_ring(
    const CartDomain& dom,
    HybridFields& f,
    double dt, double cfl, int stage,
    double& dt_next_loc
) {
    const int s = f.stride;
    double dt_min = dt_next_loc;

    #pragma omp parallel if(f.max_threads > 1) reduction(min:dt_min)
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();

        // 1) Compute primitives on ghost layers in parallel
        #pragma omp for schedule(static) nowait
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            compute_primitives_box(f, f, j, j + 1, 0, NG);
            compute_primitives_box(f, f, j, j + 1, NG + dom.nx_loc, dom.nx_tot);
        }
        #pragma omp for schedule(static)
        for (int g = 0; g < NG; ++g) {
            compute_primitives_box(f, f, g, g + 1, NG, NG + dom.nx_loc);
            int jt = NG + dom.ny_loc + g;
            compute_primitives_box(f, f, jt, jt + 1, NG, NG + dom.nx_loc);
        }

        // 2) Boundary-adjacent MUSCL slopes (i = 1, 2 and nx_loc+1, nx_loc+2; j = 1, 2 and ny_loc+1, ny_loc+2)
        const double* __restrict__ w_rho = f.w_rho.data();
        const double* __restrict__ w_u   = f.w_u.data();
        const double* __restrict__ w_v   = f.w_v.data();
        const double* __restrict__ w_p   = f.w_p.data();
        double* __restrict__ sx_rho = f.sx_rho.data();
        double* __restrict__ sx_u   = f.sx_u.data();
        double* __restrict__ sx_v   = f.sx_v.data();
        double* __restrict__ sx_p   = f.sx_p.data();
        double* __restrict__ sy_rho = f.sy_rho.data();
        double* __restrict__ sy_u   = f.sy_u.data();
        double* __restrict__ sy_v   = f.sy_v.data();
        double* __restrict__ sy_p   = f.sy_p.data();

        #pragma omp for schedule(static) nowait
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * s;
            int cols[4] = {1, NG, NG + dom.nx_loc - 1, NG + dom.nx_loc};
            for (int k = 0; k < 4; ++k) {
                int id = row + cols[k];
                sx_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - 1], w_rho[id + 1] - w_rho[id]);
                sx_u[id]   = minmod_branchless(w_u[id]   - w_u[id - 1],   w_u[id + 1]   - w_u[id]);
                sx_v[id]   = minmod_branchless(w_v[id]   - w_v[id - 1],   w_v[id + 1]   - w_v[id]);
                sx_p[id]   = minmod_branchless(w_p[id]   - w_p[id - 1],   w_p[id + 1]   - w_p[id]);
            }
        }

        int rows[4] = {1, NG, NG + dom.ny_loc - 1, NG + dom.ny_loc};
        #pragma omp for schedule(static)
        for (int k = 0; k < 4; ++k) {
            int row = rows[k] * s;
            #pragma omp simd
            for (int i = NG; i < NG + dom.nx_loc; ++i) {
                int id = row + i;
                sy_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - s], w_rho[id + s] - w_rho[id]);
                sy_u[id]   = minmod_branchless(w_u[id]   - w_u[id - s],   w_u[id + s]   - w_u[id]);
                sy_v[id]   = minmod_branchless(w_v[id]   - w_v[id - s],   w_v[id + s]   - w_v[id]);
                sy_p[id]   = minmod_branchless(w_p[id]   - w_p[id - s],   w_p[id + s]   - w_p[id]);
            }
        }

        #pragma omp single
        {
            zero_step_slopes(dom, f, NG, NG + dom.ny_loc, 1, NG + 1, true, false);
            zero_step_slopes(dom, f, NG, NG + dom.ny_loc, NG + dom.nx_loc - 1, NG + dom.nx_loc + 1, true, false);
            zero_step_slopes(dom, f, 1, NG + 1, NG, NG + dom.nx_loc, false, true);
            zero_step_slopes(dom, f, NG + dom.ny_loc - 1, NG + dom.ny_loc + 1, NG, NG + dom.nx_loc, false, true);
        }

        double thr_dt = 1e30;
        // 3a) Bottom 2 rows & Top 2 rows: parallelize along x
        int ti_beg = NG + (dom.nx_loc * tid) / nt;
        int ti_end = NG + (dom.nx_loc * (tid + 1)) / nt;
        fused_box_thread(dom, f, tid, NG, NG + 2, ti_beg, ti_end, dt, cfl, stage, thr_dt);
        fused_box_thread(dom, f, tid, NG + dom.ny_loc - 2, NG + dom.ny_loc, ti_beg, ti_end, dt, cfl, stage, thr_dt);

        // 3b) Left 2 cols & Right 2 cols for middle rows [NG+2, NG+ny_loc-2): parallelize along y
        int j_mid_beg = NG + 2;
        int j_mid_end = NG + dom.ny_loc - 2;
        int ny_mid = j_mid_end - j_mid_beg;
        int tj_beg = j_mid_beg + (ny_mid * tid) / nt;
        int tj_end = j_mid_beg + (ny_mid * (tid + 1)) / nt;
        fused_box_thread(dom, f, tid, tj_beg, tj_end, NG, NG + 2, dt, cfl, stage, thr_dt);
        fused_box_thread(dom, f, tid, tj_beg, tj_end, NG + dom.nx_loc - 2, NG + dom.nx_loc, dt, cfl, stage, thr_dt);

        if (thr_dt < dt_min) dt_min = thr_dt;
    }

    dt_next_loc = dt_min;
}

// Fallback full-box path when subdomain is smaller than 6x6
__attribute__((noinline))
void compute_full_non_overlap(
    const CartDomain& dom,
    HybridFields& f,
    double dt, double cfl, int stage,
    double& dt_next_loc
) {
    const int s = f.stride;
    double dt_min = dt_next_loc;

    #pragma omp parallel if(f.max_threads > 1) reduction(min:dt_min)
    {
        int tid = omp_get_thread_num();
        int nt  = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (int j = 0; j < dom.ny_tot; ++j) {
            compute_primitives_box(f, f, j, j + 1, 0, dom.nx_tot);
        }

        const double* __restrict__ w_rho = f.w_rho.data();
        const double* __restrict__ w_u   = f.w_u.data();
        const double* __restrict__ w_v   = f.w_v.data();
        const double* __restrict__ w_p   = f.w_p.data();
        double* __restrict__ sx_rho = f.sx_rho.data();
        double* __restrict__ sx_u   = f.sx_u.data();
        double* __restrict__ sx_v   = f.sx_v.data();
        double* __restrict__ sx_p   = f.sx_p.data();
        double* __restrict__ sy_rho = f.sy_rho.data();
        double* __restrict__ sy_u   = f.sy_u.data();
        double* __restrict__ sy_v   = f.sy_v.data();
        double* __restrict__ sy_p   = f.sy_p.data();

        #pragma omp for schedule(static) nowait
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * s;
            #pragma omp simd
            for (int i = 1; i < dom.nx_tot - 1; ++i) {
                int id = row + i;
                sx_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - 1], w_rho[id + 1] - w_rho[id]);
                sx_u[id]   = minmod_branchless(w_u[id]   - w_u[id - 1],   w_u[id + 1]   - w_u[id]);
                sx_v[id]   = minmod_branchless(w_v[id]   - w_v[id - 1],   w_v[id + 1]   - w_v[id]);
                sx_p[id]   = minmod_branchless(w_p[id]   - w_p[id - 1],   w_p[id + 1]   - w_p[id]);
            }
        }

        #pragma omp for schedule(static)
        for (int j = 1; j < dom.ny_tot - 1; ++j) {
            int row = j * s;
            #pragma omp simd
            for (int i = NG; i < NG + dom.nx_loc; ++i) {
                int id = row + i;
                sy_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - s], w_rho[id + s] - w_rho[id]);
                sy_u[id]   = minmod_branchless(w_u[id]   - w_u[id - s],   w_u[id + s]   - w_u[id]);
                sy_v[id]   = minmod_branchless(w_v[id]   - w_v[id - s],   w_v[id + s]   - w_v[id]);
                sy_p[id]   = minmod_branchless(w_p[id]   - w_p[id - s],   w_p[id + s]   - w_p[id]);
            }
        }

        #pragma omp single
        {
            zero_step_slopes(dom, f, NG, NG + dom.ny_loc, 1, dom.nx_tot - 1, true, false);
            zero_step_slopes(dom, f, 1, dom.ny_tot - 1, NG, NG + dom.nx_loc, false, true);
        }

        double thr_dt = 1e30;
        int tj_beg = NG + (dom.ny_loc * tid) / nt;
        int tj_end = NG + (dom.ny_loc * (tid + 1)) / nt;
        fused_box_thread(dom, f, tid, tj_beg, tj_end, NG, NG + dom.nx_loc, dt, cfl, stage, thr_dt);
        if (thr_dt < dt_min) dt_min = thr_dt;
    }

    dt_next_loc = dt_min;
}

__attribute__((noinline))
double compute_initial_dt(const CartDomain& dom, const HybridFields& f, double cfl) {
    const int s = f.stride;
    const double inv_dx = 1.0 / dom.dx;
    const double inv_dy = 1.0 / dom.dy;
    const double* __restrict__ rho  = f.rho.data();
    const double* __restrict__ rhou = f.rhou.data();
    const double* __restrict__ rhov = f.rhov.data();
    const double* __restrict__ E    = f.E.data();
    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);

    double dt_loc = 1e30;
    #pragma omp parallel for schedule(static) reduction(min:dt_loc)
    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        int jg = dom.j0 + (j - NG);
        int i_end = (jg < dom.step_j_glob) ? std::min(NG + dom.nx_loc, i_step_loc) : (NG + dom.nx_loc);
        #pragma omp simd reduction(min:dt_loc)
        for (int i = NG; i < i_end; ++i) {
            int id = row + i;
            double r = rho[id];
            double inv_r = 1.0 / r;
            double u = rhou[id] * inv_r;
            double v = rhov[id] * inv_r;
            double p = std::fmax(1e-12, GM1 * (E[id] - 0.5 * r * (u * u + v * v)));
            double cs = std::sqrt(GAMMA * p * inv_r);
            double rate = (std::fabs(u) + cs) * inv_dx + (std::fabs(v) + cs) * inv_dy;
            dt_loc = std::fmin(dt_loc, cfl / rate);
        }
    }
    double dt_glob = 0.0;
    MPI_Allreduce(&dt_loc, &dt_glob, 1, MPI_DOUBLE, MPI_MIN, dom.cart_comm);
    return dt_glob;
}

} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    SimConfig cfg;
    cfg.version = "v3_mpi_overlap_hybrid";
    parse_args(argc, argv, cfg);

    CartDomain dom = init_cart_domain(MPI_COMM_WORLD, cfg);
    HybridFields f;
    f.allocate(dom);

    int omp_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        omp_threads = omp_get_num_threads();
    }

    const int s = f.stride;
    const bool can_overlap = (dom.nx_loc >= 6 && dom.ny_loc >= 6);

    MPI_Barrier(dom.cart_comm);
    TimingMetrics tm;
    double t_start = MPI_Wtime();
    double t_curr = 0.0;
    int step = 0;

    // Initial CFL dt (subsequent steps fuse dt calculation into Stage 2 registers!)
    double t_r0 = MPI_Wtime();
    double dt = compute_initial_dt(dom, f, cfg.cfl);
    tm.allreduce_s += (MPI_Wtime() - t_r0);

    while (true) {
        if (cfg.steps > 0 && step >= cfg.steps) break;
        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr >= cfg.t_end) break;

        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr + dt > cfg.t_end) {
            dt = cfg.t_end - t_curr;
        }

        // Copy U^n -> U^0 in parallel preserving NUMA locality
        #pragma omp parallel for schedule(static) if(f.max_threads > 1)
        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * s;
            std::memcpy(f.rho0.data()  + row + NG, f.rho.data()  + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.rhou0.data() + row + NG, f.rhou.data() + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.rhov0.data() + row + NG, f.rhov.data() + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.E0.data()    + row + NG, f.E.data()    + row + NG, dom.nx_loc * sizeof(double));
        }

        double dt_next_loc = 1e30;
        for (int stage = 0; stage < 2; ++stage) {
            MPI_Request reqs[8];
            int nreq = 0;

            double t0 = MPI_Wtime();
            start_halo_exchange_nonblocking(dom, f, reqs, nreq);
            double t1 = MPI_Wtime();

            if (can_overlap) {
                compute_interior_overlap(dom, f, dt, cfg.cfl, stage, dt_next_loc);
                double t2 = MPI_Wtime();
                finish_halo_exchange(dom, f, reqs, nreq);
                double t3 = MPI_Wtime();
                compute_boundary_ring(dom, f, dt, cfg.cfl, stage, dt_next_loc);
                double t4 = MPI_Wtime();

                tm.halo_s += (t1 - t0) + (t3 - t2);
                tm.flux_s += (t2 - t1) + (t4 - t3);
            } else {
                finish_halo_exchange(dom, f, reqs, nreq);
                double t2 = MPI_Wtime();
                compute_full_non_overlap(dom, f, dt, cfg.cfl, stage, dt_next_loc);
                double t3 = MPI_Wtime();

                tm.halo_s += (t2 - t0);
                tm.flux_s += (t3 - t2);
            }
        }

        t_curr += dt;
        ++step;

        // Single fused MPI_Allreduce (no extra diagnostic allreduce or barrier!)
        bool more_steps = !((cfg.steps > 0 && step >= cfg.steps) ||
                            (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr >= cfg.t_end));
        if (more_steps) {
            double tr = MPI_Wtime();
            MPI_Allreduce(&dt_next_loc, &dt, 1, MPI_DOUBLE, MPI_MIN, dom.cart_comm);
            tm.allreduce_s += (MPI_Wtime() - tr);
        }
    }

    MPI_Barrier(dom.cart_comm);
    tm.total_wall_s = MPI_Wtime() - t_start;

    finalize_diagnostics_and_snapshot_soa(
        dom, cfg, s, omp_threads, step, t_curr, tm,
        f.rho.data(), f.rhou.data(), f.rhov.data(), f.E.data()
    );

    MPI_Comm_free(&dom.cart_comm);
    MPI_Finalize();
    return 0;
}
